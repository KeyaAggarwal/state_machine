import random
import json
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from collections import defaultdict
import numpy as np
from datetime import datetime


class RobotState:
    """Base class for robot states with execution logic"""
    
    def __init__(self, action_name: str, tier: str, avg_duration: float = 0):
        self.action_name = action_name
        self.tier = tier
        self.avg_duration = avg_duration
        self.entry_time = None
        self.exit_time = None
    
    def enter(self):
        """Called when entering this state"""
       # print(f"  → Entering state: [{self.tier}] {self.action_name}")
        self.entry_time = 0  # In real robot, use time.time()
        # Add robot-specific entry actions here
        # e.g., robot.set_mode(self.action_name)
    
    def execute(self) -> str:
        """Execute the state's main logic. Returns: 'success', 'failure', or 'timeout'"""
       # print(f"    ⚙️  Executing: {self.action_name} (expected ~{self.avg_duration:.1f}s)")
        
        # PLACEHOLDER: Add actual robot execution logic here
        # For now, simulate success/failure
        success_rate = 0.95  # 95% success rate
        if random.random() < success_rate:
            return 'success'
        else:
            return 'failure due to robot!!!!!'
    
    def exit(self):
        """Called when exiting this state"""
       # print(f"  ← Exiting state: {self.action_name}")
        self.exit_time = 0  # In real robot, use time.time()
        # Add robot-specific exit actions here


class HybridStateMachine:
    """
    Hybrid state machine that uses learned frequencies for probabilistic transitions
    while respecting safety constraints
    """
    
    def __init__(self, graph_data_file: str, constraint_loader=None):
        """
        Args:
            graph_data_file: Path to component_graph.json file
            constraint_loader: Optional ConstraintLoader for validation
        """
        self.states: Dict[str, RobotState] = {}
        self.transition_probabilities: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        self.constraint_loader = constraint_loader
        self.current_state: Optional[RobotState] = None
        self.execution_history: List[str] = []
        self.transition_count = 0
        
        # Load graph data
        self._load_graph(graph_data_file)
    
    def _load_graph(self, graph_file: str):
        """Load graph data and build state machine"""
        print(f"📊 Loading graph data from: {graph_file}")
        
        with open(graph_file, 'r') as f:
            data = json.load(f)
        
        # Create states
        for node_id, node_data in data['nodes'].items():
            action = node_data['action']
            tier = node_data['tier']
            avg_duration = node_data['duration_stats']['mean']
            
            self.states[node_id] = RobotState(action, tier, avg_duration)
        
        print(f"  ✓ Loaded {len(self.states)} states")
        
        # Build transition probability distributions
        transitions_by_source = defaultdict(list)
        
        for edge in data['edges']:
            from_id = edge['from']
            to_id = edge['to']
            count = edge['transition_stats']['count']
            
            transitions_by_source[from_id].append((to_id, count))
        
        # Convert counts to probabilities
        for from_id, transitions in transitions_by_source.items():
            total_count = sum(count for _, count in transitions)
            probabilities = [(to_id, count / total_count) for to_id, count in transitions]
            
            # Sort by probability (highest first) for easier debugging
            probabilities.sort(key=lambda x: x[1], reverse=True)
            self.transition_probabilities[from_id] = probabilities
        
        print(f"  ✓ Built transition probabilities for {len(self.transition_probabilities)} states")
        
        # Print some example probabilities
        print(f"\n  Example transition probabilities:")
        for state_id in list(self.transition_probabilities.keys())[:3]:
            print(f"    {state_id}:")
            for next_id, prob in self.transition_probabilities[state_id][:3]:
                print(f"      → {next_id}: {prob:.1%}")
    
    def get_start_states(self) -> List[str]:
        """Find states that could be starting points"""
        start_states = []
        
        # States with 'start' in the name
        for state_id, state in self.states.items():
            if 'start' in state.action_name.lower():
                start_states.append(state_id)
        
        # If no explicit start states, use states with no incoming edges
        if not start_states:
            has_incoming = set()
            for transitions in self.transition_probabilities.values():
                for next_id, _ in transitions:
                    has_incoming.add(next_id)
            
            start_states = [sid for sid in self.states.keys() if sid not in has_incoming]
        
        return start_states[:5]  # Limit to top 5
    
    def get_end_states(self) -> List[str]:
        """Find states that could be ending points"""
        end_states = []
        
        # States with 'end' in the name
        for state_id, state in self.states.items():
            if 'end' in state.action_name.lower():
                end_states.append(state_id)
        
        # If no explicit end states, use states with no outgoing edges
        if not end_states:
            end_states = [sid for sid in self.states.keys() 
                         if sid not in self.transition_probabilities]
        
        return end_states
    
    def is_valid_end_state(self, state_id: str, execution_history: List[str]) -> bool:
        """Check if this state can be a valid end state given the execution history"""
        if self.constraint_loader is None:
            # Without constraints, any end state is valid
            return True
        
        # For constraint-aware mode, check if all prerequisites for END have been met
        # by checking if any constraint prevents reaching END
        for constraint in self.constraint_loader.constraints:
            if constraint.constraint_type == 'prerequisite':
                prerequisite, required = constraint.actions
                # If END is required, check if prerequisite has occurred
                if constraint.matches_action('End', required):
                    has_prerequisite = any(constraint.matches_action(action, prerequisite) 
                                          for action in execution_history)
                    if not has_prerequisite:
                        return False
        
        return True
    
    def select_next_state(self, current_state_id: str, allow_invalid: bool = False, debug: bool = False) -> Optional[str]:
        """
        Select next state probabilistically based on learned frequencies.
        Uses DFS-style constraint validation: checks validity BEFORE selection.
        
        Args:
            current_state_id: ID of current state
            allow_invalid: If True, ignores constraints (not recommended)
            debug: If True, prints detailed constraint check info
        
        Returns:
            State ID of next state, or None if no valid transitions
        """
        if current_state_id not in self.transition_probabilities:
            return None
        
        candidates = self.transition_probabilities[current_state_id]
        current_action = self.states[current_state_id].action_name
        
        # FILTER CANDIDATES FIRST (before any selection)
        if self.constraint_loader and not allow_invalid:
            valid_candidates = []
            rejected_reasons = {}
            
            for next_id, prob in candidates:
                next_action = self.states[next_id].action_name
                
                # Check if transition is valid given history
                # This matches DFS approach: validate based on current execution history
                if self.constraint_loader.validate_transition(
                    current_action,
                    next_action,
                    self.execution_history
                ):
                    valid_candidates.append((next_id, prob))
            
            # If no valid options, return None to signal dead end
            if not valid_candidates:
                return None
            
            # Use only valid candidates
            candidates = valid_candidates
        
        # THEN SELECT from filtered candidates
        state_ids = [sid for sid, _ in candidates]
        probabilities = [prob for _, prob in candidates]
        
        # Renormalize probabilities if filtered
        if self.constraint_loader and not allow_invalid:
            total_prob = sum(probabilities)
            probabilities = [p / total_prob for p in probabilities]
        
        # Select randomly based on probabilities
        selected = random.choices(state_ids, weights=probabilities, k=1)[0]
        
        return selected
    
    def execute_sequence(self, start_state_id: str = None, max_steps: int = 50) -> bool:
        """
        Execute a complete sequence from start to end
        
        Args:
            start_state_id: Starting state (if None, selects randomly from start states)
            max_steps: Maximum number of transitions to prevent infinite loops
        
        Returns:
            True if sequence completed successfully, False otherwise
        """
        # Initialize
        if start_state_id is None:
            start_states = self.get_start_states()
            if not start_states:
                print("❌ No start states found!")
                return False
            start_state_id = random.choice(start_states)
        
        end_states = set(self.get_end_states())
        
        self.current_state = self.states[start_state_id]
        self.execution_history = [self.current_state.action_name]
        self.transition_count = 0
        
        print(f"\n{'='*70}")
        print(f"🤖 STARTING SEQUENCE EXECUTION")
        print(f"{'='*70}")
        print(f"Start state: {start_state_id}")
        print(f"End states: {end_states}")
        print(f"{'='*70}\n")
        
        # Execute start state
        self.current_state.enter()
        execution_result = self.current_state.execute()
        
        if execution_result == 'failure':
            print(f"❌ Start state failed!")
            return False
        
        self.current_state.exit()
        
        # Main execution loop
        while self.transition_count < max_steps:
            current_state_id = self._get_state_id(self.current_state)
            
            # Check if we've reached an end state
            if current_state_id in end_states:
                # Validate that this is a proper end state
                if not self.is_valid_end_state(current_state_id, self.execution_history):
                    print(f"\n    ⚠️  Reached {self.current_state.action_name} but constraints not satisfied")
                    print(f"    History: {self.execution_history}")
                    # Try to find next state instead of terminating
                    next_state_id = self.select_next_state(current_state_id)
                    if next_state_id is None:
                        print(f"\n❌ No valid transitions and END state is not valid")
                        self._print_execution_summary()
                        return False
                    
                    next_state = self.states[next_state_id]
                    self.current_state = next_state
                    self.execution_history.append(next_state.action_name)
                    self.transition_count += 1
                    next_state.enter()
                    execution_result = next_state.execute()
                    if execution_result == 'failure':
                        print(f"❌ State execution failed: {next_state_id}")
                        self._print_execution_summary()
                        return False
                    next_state.exit()
                    continue
                
                print(f"\n{'='*70}")
                print(f"✅ SEQUENCE COMPLETED SUCCESSFULLY!")
                print(f"{'='*70}")
                print(f"Total steps: {self.transition_count}")
                print(f"Final state: {current_state_id}")
                self._print_execution_summary()
                return True
            
            # Select next state
            #print(f"\nStep {self.transition_count + 1}:")
            next_state_id = self.select_next_state(current_state_id)
            
            if next_state_id is None:
                print(f"\n❌ No valid next state! Sequence terminated.")
                self._print_execution_summary()
                return False
            
            # Transition to next state
            next_state = self.states[next_state_id]
            self.current_state = next_state
            self.execution_history.append(next_state.action_name)
            self.transition_count += 1
            
            # Execute next state
            next_state.enter()
            execution_result = next_state.execute()
            
            if execution_result == 'failure':
                print(f"❌ State execution failed: {next_state_id}")
                self._print_execution_summary()
                return False
            
            next_state.exit()
        
        # Max steps reached
        print(f"\n⚠️  Maximum steps ({max_steps}) reached without reaching end state")
        self._print_execution_summary()
        return False
    
    def _get_state_id(self, state: RobotState) -> str:
        """Get the ID of a state object"""
        for state_id, s in self.states.items():
            if s is state:
                return state_id
        return None
    
    def _print_execution_summary(self):
        """Print summary of execution"""
        print(f"\n{'='*70}")
        print(f"EXECUTION SUMMARY")
        print(f"{'='*70}")
        print(f"Total transitions: {self.transition_count}")
        '''
        print(f"\nSequence executed:")
        for i, action in enumerate(self.execution_history, 1):
            print(f"  {i}. {action}")
        '''
        print(f"{'='*70}\n")
    
    def run_multiple_trials(self, num_trials: int = 10, max_steps: int = 50):
        """
        Run multiple trials and collect statistics
        
        Args:
            num_trials: Number of trials to run
            max_steps: Maximum steps per trial
        """
        print(f"\n{'='*70}")
        print(f"🔬 RUNNING {num_trials} TRIALS")
        print(f"{'='*70}\n")
        
        results = {
            'successful': 0,
            'failed': 0,
            'sequences': [],
            'sequence_lengths': []
        }
        
        for trial in range(num_trials):
            print(f"\n{'─'*70}")
            print(f"Trial {trial + 1}/{num_trials}")
            print(f"{'─'*70}")
            
            success = self.execute_sequence(max_steps=max_steps)
            
            if success:
                results['successful'] += 1
                results['sequences'].append(list(self.execution_history))
                results['sequence_lengths'].append(len(self.execution_history))
            else:
                results['failed'] += 1
        
        # Print statistics
        print(f"\n{'='*70}")
        print(f"📊 TRIAL RESULTS")
        print(f"{'='*70}")
        print(f"Successful: {results['successful']}/{num_trials} ({results['successful']/num_trials*100:.1f}%)")
        print(f"Failed: {results['failed']}/{num_trials}")
        
        if results['sequence_lengths']:
            print(f"\nSequence length statistics:")
            print(f"  Mean: {np.mean(results['sequence_lengths']):.1f} steps")
            print(f"  Median: {np.median(results['sequence_lengths']):.1f} steps")
            print(f"  Min: {np.min(results['sequence_lengths'])} steps")
            print(f"  Max: {np.max(results['sequence_lengths'])} steps")
        
        print(f"{'='*70}\n")
        
        return results
    
    def save_sequences_to_file(self, results: dict, output_file: str = "successful_sequences.txt"):
        """
        Save all successful sequences to a file
        
        Args:
            results: Results dictionary from run_multiple_trials
            output_file: Path to output file
        """
        if not results['sequences']:
            print(f"⚠️  No successful sequences to save")
            return
        
        with open(output_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write(f"SUCCESSFUL SEQUENCES\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"Total successful sequences: {len(results['sequences'])}\n")
            f.write(f"Success rate: {len(results['sequences'])}/{len(results['sequences']) + results['failed']} ")
            f.write(f"({100*len(results['sequences'])/(len(results['sequences']) + results['failed']):.1f}%)\n\n")
            
            for i, sequence in enumerate(results['sequences'], 1):
                f.write(f"Sequence {i} (length: {len(sequence)} steps):\n")
                for j, action in enumerate(sequence, 1):
                    f.write(f"  {j}. {action}\n")
                f.write("\n")
            
            f.write("="*70 + "\n")
        
        print(f"✅ Saved {len(results['sequences'])} successful sequences to {output_file}")





# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    graph_file = project_root / "Final_processing" / "Stage1_Results" / "Task3" / "component_graph.json"
    constraints_file = project_root / "Final_processing" / "Redone_Actions_by_Task" / "Task3" / "constraints.txt"
    output_sequences_file = project_root / "Final_processing" / "successful_sequences2_0.txt"
    
    # Option 1: Without constraints (pure probabilistic)
    print("="*70)
    print("OPTION 1: Pure Probabilistic State Machine (No Constraints)")
    print("="*70)
    
    state_machine = HybridStateMachine(str(graph_file))
    state_machine.execute_sequence(max_steps=30)
    
    # Option 2: With constraints (hybrid)
    print("\n\n")
    print("="*70)
    print("OPTION 2: Hybrid State Machine (With Constraints)")
    print("="*70)
    
    # You'll need to import your ConstraintLoader
    # from your main script and load constraints
    try:
        from xml_parser.current_pipeline.csv_parse_visual_corrected import ConstraintLoader
    except ModuleNotFoundError:
        from csv_parse_visual_corrected import ConstraintLoader

    constraint_loader = ConstraintLoader(str(constraints_file))
    state_machine_hybrid = HybridStateMachine(str(graph_file), constraint_loader)
    state_machine_hybrid.execute_sequence(max_steps=30)
    
    # Option 3: Run multiple trials
    print("\n\n")
    print("="*70)
    print("OPTION 3: Multiple Trial Analysis (With Constraints)")
    print("="*70)
    
    results = state_machine_hybrid.run_multiple_trials(num_trials=100, max_steps=30)
    state_machine_hybrid.save_sequences_to_file(results, str(output_sequences_file))