import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple, Optional
from collections import defaultdict, Counter
import json
from pathlib import Path
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import FancyBboxPatch


# ============================================================================
# CONSTRAINT SYSTEM
# ============================================================================

@dataclass
@dataclass
class SequenceConstraint:
    """Represents a constraint that a sequence must follow"""
    constraint_type: str  # 'prerequisite', 'forbidden_before', 'required_sequence', 'forbidden_sequence', 'forbidden_after', 'immediate_follow'
    actions: List[str]
    description: str = ""
    case_sensitive: bool = False
    
    def matches_action(self, action: str, target: str) -> bool:
        """Check if an action matches a target (with case sensitivity option)"""
        if self.case_sensitive:
            return target in action
        else:
            return target.lower() in action.lower()


class ConstraintLoader:
    """Loads and parses constraints from a text file"""
    
    def __init__(self, constraint_file: str = None):
        self.constraints: List[SequenceConstraint] = []
        if constraint_file and Path(constraint_file).exists():
            self.load_constraints(constraint_file)
    
    def load_constraints(self, filepath: str):
        """Load constraints from a text file
        
        Format:
        # Comments start with #
        
        PREREQUISITE: action_that_must_happen_first -> action_that_requires_it
        FORBIDDEN_BEFORE: action_that_cannot_happen -> until_this_happens
        REQUIRED_SEQUENCE: action1 -> action2 -> action3
        FORBIDDEN_SEQUENCE: action1 -> action2
        FORBIDDEN_AFTER: action_that_happened -> action_that_is_now_forbidden
        IMMEDIATE_FOLLOW: action_that_just_happened -> action_that_must_be_next
        CASE_SENSITIVE: true/false (optional, applies to following constraints)
        
        Examples:
        PREREQUISITE: lift -> put down
        PREREQUISITE: pick up -> place
        PREREQUISITE: open -> close
        FORBIDDEN_BEFORE: close -> open
        REQUIRED_SEQUENCE: start -> lift -> move -> place -> end
        FORBIDDEN_SEQUENCE: end -> start
        FORBIDDEN_AFTER: Thread_LeftArm -> Orient_Sleeve_R
        IMMEDIATE_FOLLOW: Thread_Left -> OverLeftShoulder
        """
        print(f"\n📋 Loading constraints from: {filepath}")
        
        case_sensitive = False
        
        with open(filepath, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                
                # Skip empty lines and comments
                if not line or line.startswith('#'):
                    continue
                
                # Handle case sensitivity setting
                if line.upper().startswith('CASE_SENSITIVE:'):
                    value = line.split(':', 1)[1].strip().lower()
                    case_sensitive = value in ('true', 'yes', '1')
                    print(f"  Setting case_sensitive = {case_sensitive}")
                    continue
                
                # Parse constraint
                try:
                    if ':' not in line:
                        print(f"  ⚠️  Line {line_num}: Invalid format (missing colon)")
                        continue
                    
                    constraint_type, rest = line.split(':', 1)
                    constraint_type = constraint_type.strip().upper()
                    rest = rest.strip()
                    
                    if '->' not in rest:
                        print(f"  ⚠️  Line {line_num}: Invalid format (missing ->)")
                        continue
                    
                    actions = [a.strip() for a in rest.split('->')]
                    
                    if constraint_type == 'PREREQUISITE':
                        if len(actions) != 2:
                            print(f"  ⚠️  Line {line_num}: PREREQUISITE needs exactly 2 actions")
                            continue
                        self.constraints.append(SequenceConstraint(
                            constraint_type='prerequisite',
                            actions=actions,
                            description=f"{actions[0]} must occur before {actions[1]}",
                            case_sensitive=case_sensitive
                        ))
                        print(f"  ✓ PREREQUISITE: {actions[0]} must occur before {actions[1]}")
                    
                    elif constraint_type == 'FORBIDDEN_BEFORE':
                        if len(actions) != 2:
                            print(f"  ⚠️  Line {line_num}: FORBIDDEN_BEFORE needs exactly 2 actions")
                            continue
                        self.constraints.append(SequenceConstraint(
                            constraint_type='forbidden_before',
                            actions=actions,
                            description=f"{actions[0]} cannot occur before {actions[1]}",
                            case_sensitive=case_sensitive
                        ))
                        print(f"  ✓ FORBIDDEN_BEFORE: {actions[0]} cannot occur before {actions[1]}")
                    
                    elif constraint_type == 'REQUIRED_SEQUENCE':
                        if len(actions) < 2:
                            print(f"  ⚠️  Line {line_num}: REQUIRED_SEQUENCE needs at least 2 actions")
                            continue
                        self.constraints.append(SequenceConstraint(
                            constraint_type='required_sequence',
                            actions=actions,
                            description=f"Required sequence: {' -> '.join(actions)}",
                            case_sensitive=case_sensitive
                        ))
                        print(f"  ✓ REQUIRED_SEQUENCE: {' -> '.join(actions)}")
                    
                    elif constraint_type == 'FORBIDDEN_SEQUENCE':
                        if len(actions) < 2:
                            print(f"  ⚠️  Line {line_num}: FORBIDDEN_SEQUENCE needs at least 2 actions")
                            continue
                        self.constraints.append(SequenceConstraint(
                            constraint_type='forbidden_sequence',
                            actions=actions,
                            description=f"Forbidden sequence: {' -> '.join(actions)}",
                            case_sensitive=case_sensitive
                        ))
                        print(f"  ✓ FORBIDDEN_SEQUENCE: {' -> '.join(actions)}")
                    elif constraint_type == 'FORBIDDEN_AFTER':
                        if len(actions) != 2:
                            print(f"  ⚠️  Line {line_num}: FORBIDDEN_AFTER needs exactly 2 actions")
                            continue
                        self.constraints.append(SequenceConstraint(
                            constraint_type='forbidden_after',
                            actions=actions,
                            description=f"{actions[1]} cannot occur if {actions[0]} has already occurred",
                            case_sensitive=case_sensitive
                        ))
                        print(f"  ✓ FORBIDDEN_AFTER: {actions[1]} cannot occur if {actions[0]} has occurred")

                    elif constraint_type == 'IMMEDIATE_FOLLOW':
                        if len(actions) != 2:
                            print(f"  ⚠️  Line {line_num}: IMMEDIATE_FOLLOW needs exactly 2 actions")
                            continue
                        self.constraints.append(SequenceConstraint(
                            constraint_type='immediate_follow',
                            actions=actions,
                            description=f"{actions[1]} must occur immediately after {actions[0]}",
                            case_sensitive=case_sensitive
                        ))
                        print(f"  ✓ IMMEDIATE_FOLLOW: {actions[1]} must occur immediately after {actions[0]}")
                    
                    else:
                        print(f"  ⚠️  Line {line_num}: Unknown constraint type '{constraint_type}'")
                
                except Exception as e:
                    print(f"  ⚠️  Line {line_num}: Error parsing - {e}")
        
        print(f"\n✓ Loaded {len(self.constraints)} constraints")
    
    def validate_transition(self, from_action: str, to_action: str, path_history: List[str]) -> bool:
        """Check if a transition from from_action to to_action is valid given the path history
        
        Args:
            from_action: The current action
            to_action: The next action being considered
            path_history: List of all actions in the current path so far
        
        Returns:
            True if the transition is valid, False otherwise
        """
        for constraint in self.constraints:
            if constraint.constraint_type == 'prerequisite':
                # Check if to_action requires the prerequisite
                prerequisite, required = constraint.actions
                if constraint.matches_action(to_action, required):
                    # Check if prerequisite has occurred in path
                    has_prerequisite = any(constraint.matches_action(action, prerequisite) 
                                          for action in path_history)
                    if not has_prerequisite:
                        return False
            
            elif constraint.constraint_type == 'forbidden_before':
                # Check if to_action is forbidden before some other action
                forbidden, must_happen_first = constraint.actions
                if constraint.matches_action(to_action, forbidden):
                    # Check if must_happen_first has occurred
                    has_occurred = any(constraint.matches_action(action, must_happen_first) 
                                      for action in path_history)
                    if not has_occurred:
                        return False
            
            elif constraint.constraint_type == 'required_sequence':
                # Required sequence means ALL actions must occur in order
                required_seq = constraint.actions
                
                # Build current sequence of matching actions
                matching_actions = []
                for action in path_history + [to_action]:
                    for req_action in required_seq:
                        if constraint.matches_action(action, req_action):
                            matching_actions.append(req_action)
                            break
                
                # Check if all required actions are present
                unique_matching = list(dict.fromkeys(matching_actions))  # Remove duplicates, preserve order
                
                # If we have any of the required actions, check order
                if matching_actions:
                    seq_indices = []
                    for action in matching_actions:
                        try:
                            idx = required_seq.index(action)
                            seq_indices.append(idx)
                        except ValueError:
                            continue
                    
                    # Check if indices are monotonically increasing
                    if seq_indices != sorted(seq_indices):
                        return False
                
                # If we're trying to reach end node, all required sequence actions must be present
                if 'end' in to_action.lower():
                    unique_matching = list(dict.fromkeys(matching_actions))  # Remove duplicates
                    if len(unique_matching) < len(required_seq):
                        # Trying to end but haven't visited all required actions
                        return False
            
            elif constraint.constraint_type == 'forbidden_sequence':
                # Check if adding to_action would create a forbidden sequence
                forbidden_seq = constraint.actions
                recent_actions = (path_history + [to_action])[-len(forbidden_seq):]
                
                # Check if recent actions match the forbidden sequence
                if len(recent_actions) == len(forbidden_seq):
                    matches = all(
                        constraint.matches_action(recent_actions[i], forbidden_seq[i])
                        for i in range(len(forbidden_seq))
                    )
                    if matches:
                        return False
            
            elif constraint.constraint_type == 'forbidden_after':
                # Check if to_action is forbidden because a triggering action has occurred
                triggering_action, forbidden_action = constraint.actions
                if constraint.matches_action(to_action, forbidden_action):
                    # Check if the triggering action has occurred anywhere in history
                    has_triggered = any(constraint.matches_action(action, triggering_action) 
                                       for action in path_history)
                    if has_triggered:
                        return False

            elif constraint.constraint_type == 'immediate_follow':
                # If from_action matches triggering action, to_action must be immediate_next
                triggering_action, immediate_next = constraint.actions
                if constraint.matches_action(from_action, triggering_action):
                    if not constraint.matches_action(to_action, immediate_next):
                        return False
        
        return True


# ============================================================================
# UTILITY FUNCTIONS (eliminates redundancy)
# ============================================================================

def calculate_duration_stats(durations: List[float], count: int) -> Dict:
    """Calculate statistics for a list of durations"""
    if not durations:
        return {
            'mean': 0,
            'median': 0,
            'std': 0,
            'min': 0,
            'max': 0,
            'count': 0
        }
    
    return {
        'mean': np.mean(durations),
        'median': np.median(durations),
        'std': np.std(durations),
        'min': np.min(durations),
        'max': np.max(durations),
        'count': count
    }


def read_csv_with_fallback_encoding(csv_file: str) -> pd.DataFrame:
    """Read CSV with multiple encoding attempts"""
    encodings = ['utf-8', 'utf-16', 'utf-16-le', 'utf-16-be', 'latin-1', 'cp1252']
    
    for encoding in encodings:
        try:
            return pd.read_csv(csv_file, encoding=encoding)
        except (UnicodeDecodeError, UnicodeError):
            continue
    
    raise ValueError(f"Could not decode file with any encoding: {encodings}")


def safe_export(func, output_name: str, *args, **kwargs):
    """Safely execute export function with error handling"""
    try:
        func(*args, **kwargs)
    except Exception as e:
        print(f"  ⚠️  Could not generate {output_name}: {e}")


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class Annotation:
    """Represents a single annotation from CSV file"""
    tier: str
    value: str
    start_time: float
    end_time: float
    duration: float
    annotation_id: str
    parent_id: Optional[str] = None


@dataclass
class ActionTransition:
    """Represents a transition from one action to another"""
    from_action: str
    to_action: str
    from_tier: str
    to_tier: str
    durations: List[float] = field(default_factory=list)
    count: int = 0
    
    def add_occurrence(self, duration: float):
        """Add a new occurrence of this transition"""
        self.durations.append(duration)
        self.count += 1
    
    def get_stats(self) -> Dict:
        """Get statistics for this transition"""
        return calculate_duration_stats(self.durations, self.count)


@dataclass
class ActionNode:
    """Represents a node in the action graph"""
    action: str
    tier: str
    occurrences: int = 0
    total_duration: float = 0
    durations: List[float] = field(default_factory=list)
    
    def add_occurrence(self, duration: float):
        """Add a new occurrence of this action"""
        self.occurrences += 1
        self.total_duration += duration
        self.durations.append(duration)
    
    def get_average_duration(self) -> float:
        """Get the average duration of this action"""
        return self.total_duration / self.occurrences if self.occurrences > 0 else 0
    
    def get_stats(self) -> Dict:
        """Get statistics for this action"""
        return calculate_duration_stats(self.durations, self.occurrences)


@dataclass
class ActionSequence:
    """Represents a sequence of actions performed"""
    task_name: str
    csv_file: str
    component_annotations: List[Annotation]
    total_duration: float


# ============================================================================
# ACTION SEQUENCE GRAPH
# ============================================================================

class ActionSequenceGraph:
    """Directed graph of action sequences with duration tracking"""
    
    # Class constants (eliminates redundancy)
    TIER_COLORS = {
        'Component': '#4ECDC4',
        'Subtask': '#FF6B6B',
    }
    
    def __init__(self, constraint_loader: ConstraintLoader = None):
        self.nodes: Dict[Tuple[str, str], ActionNode] = {}
        self.edges: Dict[Tuple[str, str, str, str], ActionTransition] = {}
        self.sequences_processed: int = 0
        self.raw_sequences: List[List[Tuple[str, str]]] = []
        self.constraint_loader = constraint_loader or ConstraintLoader()
        
    def add_node(self, action: str, tier: str, duration: float):
        """Add or update a node in the graph"""
        key = (action, tier)
        if key not in self.nodes:
            self.nodes[key] = ActionNode(action=action, tier=tier)
        self.nodes[key].add_occurrence(duration)
    
    def add_edge(self, from_action: str, from_tier: str, to_action: str, to_tier: str, duration: float):
        """Add or update an edge in the graph"""
        key = (from_action, from_tier, to_action, to_tier)
        if key not in self.edges:
            self.edges[key] = ActionTransition(
                from_action=from_action,
                to_action=to_action,
                from_tier=from_tier,
                to_tier=to_tier
            )
        self.edges[key].add_occurrence(duration)
    
    def add_sequence(self, annotations: List[Annotation]):
        """Add a sequence of annotations to the graph, breaking at start/end boundaries"""
        if not annotations:
            return
        
        sorted_anns = sorted(annotations, key=lambda x: x.start_time)
        
        # Split into sub-sequences based on start/end markers
        sequences = []
        current_seq = []
        
        for ann in sorted_anns:
            current_seq.append(ann)
            
            if 'end' in ann.value.lower():
                if current_seq:
                    sequences.append(current_seq)
                current_seq = []
            elif 'start' in ann.value.lower() and len(current_seq) > 1:
                if len(current_seq) > 1:
                    sequences.append(current_seq[:-1])
                current_seq = [ann]
        
        if current_seq:
            sequences.append(current_seq)
        
        # Process each sub-sequence
        for seq in sequences:
            if not seq:
                continue
            
            # Store raw sequence
            raw_seq = [(ann.value, ann.tier) for ann in seq]
            self.raw_sequences.append(raw_seq)

            # Add nodes
            for ann in seq:
                self.add_node(ann.value, ann.tier, ann.duration)
            
            # Add edges (with safety check)
            for i in range(len(seq) - 1):
                current = seq[i]
                next_ann = seq[i + 1]
                
                current_is_end = 'end' in current.value.lower()
                next_is_start = 'start' in next_ann.value.lower()
                
                if not (current_is_end and next_is_start):
                    self.add_edge(
                        current.value,
                        current.tier,
                        next_ann.value,
                        next_ann.tier,
                        next_ann.duration
                    )
        
        self.sequences_processed += 1
    
    def find_start_nodes(self) -> List[Tuple[str, str]]:
        """Find nodes that are likely starting points in sequences"""
        target_nodes = set()
        for (_, _, to_action, to_tier), _ in self.edges.items():
            target_nodes.add((to_action, to_tier))
        
        start_nodes = []
        for (action, tier) in self.nodes.keys():
            if 'start' in action.lower() or (action, tier) not in target_nodes:
                start_nodes.append((action, tier))
        
        return start_nodes if start_nodes else list(self.nodes.keys())[:5]
    
    def build_networkx_graph(self, min_count: int = 1) -> nx.DiGraph:
        """Build a NetworkX graph from the action sequence graph"""
        G = nx.DiGraph()
        
        for (action, tier), node in self.nodes.items():
            node_id = f"{tier}::{action}"
            G.add_node(node_id, 
                      action=action,
                      tier=tier,
                      occurrences=node.occurrences,
                      avg_duration=node.get_average_duration())
        
        for (from_action, from_tier, to_action, to_tier), transition in self.edges.items():
            if transition.count >= min_count:
                from_id = f"{from_tier}::{from_action}"
                to_id = f"{to_tier}::{to_action}"
                stats = transition.get_stats()
                
                G.add_edge(from_id, to_id,
                          weight=transition.count,
                          avg_duration=stats['mean'],
                          count=transition.count)
        
        return G
    
    @staticmethod
    def format_node_label(action: str, occurrences: int, avg_duration: float = None, 
                         max_length: int = 30) -> str:
        """Format a node label with optional truncation"""
        if len(action) > max_length:
            action = action[:max_length-3] + '...'
        
        if avg_duration is not None:
            return f"{action}\nn={occurrences}\n{avg_duration:.1f}s"
        else:
            return f"{action}\n(n={occurrences})"
    
    @staticmethod
    def calculate_edge_widths(G: nx.DiGraph, edges: list, 
                             min_width: float = 1, max_width: float = 5) -> List[float]:
        """Calculate edge widths based on normalized weights"""
        if not edges:
            return []
        weights = [G[u][v]['count'] for u, v in edges]
        max_weight = max(weights) if weights else 1
        return [min_width + (w / max_weight) * (max_width - min_width) for w in weights]
    
    def export_to_dict(self) -> Dict:
        """Export graph to dictionary format"""
        nodes_data = {}
        for (action, tier), node in self.nodes.items():
            key = f"{tier}::{action}"
            nodes_data[key] = {
                'action': action,
                'tier': tier,
                'occurrences': node.occurrences,
                'duration_stats': node.get_stats()
            }
        
        edges_data = []
        for (from_action, from_tier, to_action, to_tier), transition in self.edges.items():
            edges_data.append({
                'from': f"{from_tier}::{from_action}",
                'to': f"{to_tier}::{to_action}",
                'from_action': from_action,
                'from_tier': from_tier,
                'to_action': to_action,
                'to_tier': to_tier,
                'transition_stats': transition.get_stats()
            })
        
        return {
            'metadata': {
                'sequences_processed': self.sequences_processed,
                'total_nodes': len(self.nodes),
                'total_edges': len(self.edges),
                'raw_sequences_count': len(self.raw_sequences)
            },
            'nodes': nodes_data,
            'edges': edges_data
        }
    
    def get_most_common_paths(self, top_n: int = 10) -> List[Tuple]:
        """Get the most common transition paths"""
        sorted_edges = sorted(
            self.edges.items(),
            key=lambda x: x[1].count,
            reverse=True
        )
        return sorted_edges[:top_n]

    def visualize_graph(self, output_file: str = None, 
                       min_count: int = 1,
                       layout: str = 'spring',
                       figsize: Tuple[int, int] = (20, 15),
                       show_durations: bool = True,
                       node_size_scale: float = 100):
        """Visualize the action sequence graph"""
        G = self.build_networkx_graph(min_count)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Calculate layout
        if layout == 'spring':
            pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        elif layout == 'circular':
            pos = nx.circular_layout(G)
        elif layout == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(G)
        else:
            pos = nx.spring_layout(G, seed=42)
        
        # Node colors and sizes
        node_colors = [self.TIER_COLORS.get(G.nodes[node]['tier'], '#CCCCCC') for node in G.nodes()]
        node_sizes = [max(G.nodes[node]['occurrences'] * node_size_scale, 300) for node in G.nodes()]
        
        # Draw nodes
        nx.draw_networkx_nodes(G, pos, 
                              node_color=node_colors,
                              node_size=node_sizes,
                              alpha=0.8,
                              ax=ax)
        
        # Draw labels
        labels = {
            node: self.format_node_label(
                G.nodes[node]['action'],
                G.nodes[node]['occurrences'],
                max_length=30
            )
            for node in G.nodes()
        }
        
        nx.draw_networkx_labels(G, pos, labels, 
                               font_size=8,
                               font_weight='bold',
                               ax=ax)
        
        # Draw edges
        edges = list(G.edges())
        edge_widths = self.calculate_edge_widths(G, edges, min_width=1, max_width=5)
        
        nx.draw_networkx_edges(G, pos,
                              width=edge_widths,
                              alpha=0.6,
                              edge_color='gray',
                              arrows=True,
                              arrowsize=15,
                              arrowstyle='->',
                              connectionstyle='arc3,rad=0.1',
                              ax=ax)
        
        # Draw edge labels
        if show_durations:
            edge_labels = {
                (u, v): f"n={G[u][v]['count']}\n{G[u][v]['avg_duration']:.1f}s"
                for u, v in edges
            }
            
            nx.draw_networkx_edge_labels(G, pos, edge_labels,
                                        font_size=6,
                                        font_color='darkblue',
                                        ax=ax)
        
        # Legend
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', 
                      markerfacecolor=self.TIER_COLORS['Component'], 
                      markersize=10, label='Component'),
            plt.Line2D([0], [0], marker='o', color='w',
                      markerfacecolor=self.TIER_COLORS['Subtask'], 
                      markersize=10, label='Subtask')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        ax.set_title(f'Action Sequence Graph\n{len(G.nodes())} nodes, {len(G.edges())} edges (min_count={min_count})',
                    fontsize=16, fontweight='bold', pad=20)
        ax.axis('off')
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"    Graph visualization saved to {output_file}")
        else:
            plt.show()
        
        plt.close()
        return G

    def find_all_valid_paths(self, max_paths: int = 100, min_frequency: int = 1):
        """Find all valid paths from start to end nodes, ranked by frequency
        
        Uses DFS with:
        - Constraint validation during exploration (not after)
        - Exploration up to 1000 paths
        - Allows node revisits with depth limit
        
        Args:
            max_paths: Maximum number of paths to return
            min_frequency: Minimum frequency threshold for edge inclusion
        
        Returns:
            List of (path, min_freq, avg_freq) tuples, sorted by frequency
        """
        
        # Find start and end nodes
        start_nodes = self.find_start_nodes()
        
        # Find end nodes
        end_nodes = []
        outgoing_counts = defaultdict(int)
        for (from_action, from_tier, _, _), _ in self.edges.items():
            outgoing_counts[(from_action, from_tier)] += 1
        
        for (action, tier) in self.nodes.keys():
            if 'end' in action.lower() or (action, tier) not in outgoing_counts:
                end_nodes.append((action, tier))
        
        print(f"  Found {len(start_nodes)} start nodes and {len(end_nodes)} end nodes")
        
        # Build adjacency list with frequencies, sorted by frequency
        adj = defaultdict(list)
        for (from_action, from_tier, to_action, to_tier), transition in self.edges.items():
            if transition.count >= min_frequency:
                from_key = (from_action, from_tier)
                to_key = (to_action, to_tier)
                adj[from_key].append((to_key, transition.count))
        
        # Sort adjacency lists by frequency (descending)
        for node in adj:
            adj[node].sort(key=lambda x: x[1], reverse=True)
        
        # Store all valid paths
        valid_paths = []
        paths_explored = 0
        max_paths_to_explore = 1000
        max_depth = len(self.nodes) + 5  # Depth limit for revisits
        
        def dfs_find_paths(current_node, path, path_frequencies, visited, depth):
            """DFS that validates constraints DURING exploration"""
            nonlocal paths_explored
            
            # Stop if we've explored enough
            if paths_explored >= max_paths_to_explore:
                return
            
            # Stop if path is too deep
            if depth > max_depth:
                return
            
            # Check if we've reached an end node
            if current_node in end_nodes and len(path) > 1:
                paths_explored += 1
                
                # Calculate scores
                min_freq = min(path_frequencies) if path_frequencies else 0
                avg_freq = sum(path_frequencies) / len(path_frequencies) if path_frequencies else 0
                
                valid_paths.append((path, min_freq, avg_freq))
                return
            
            # Explore neighbors
            if current_node in adj:
                for next_node, edge_freq in adj[current_node]:
                    # Don't revisit nodes
                    if next_node not in visited:
                        # Validate transition DURING exploration (like original code)
                        path_actions = [action for action, _ in path]
                        
                        if self.constraint_loader.validate_transition(
                            current_node[0],  # from_action
                            next_node[0],     # to_action
                            path_actions      # history so far
                        ):
                            dfs_find_paths(
                                next_node,
                                path + [next_node],
                                path_frequencies + [edge_freq],
                                visited | {next_node},
                                depth + 1
                            )
        
        # Start DFS from each start node
        print(f"  Searching for valid paths (up to {max_paths_to_explore} explorations)...")
        sorted_starts = sorted(start_nodes, key=lambda n: self.nodes[n].occurrences, reverse=True)
        
        for start_node in sorted_starts:
            dfs_find_paths(start_node, [start_node], [], {start_node}, 0)
        
        # Sort by frequency and return top N
        valid_paths.sort(key=lambda x: (x[1], x[2]), reverse=True)
        
        # Deduplicate paths to ensure no identical sequences are returned
        seen_paths = set()
        result = []
        for path, min_freq, avg_freq in valid_paths:
            path_tuple = tuple((action, tier) for action, tier in path)
            if path_tuple not in seen_paths:
                seen_paths.add(path_tuple)
                result.append((path, min_freq, avg_freq))
                if len(result) >= max_paths:
                    break
        
        print(f"  Found {len(result)} unique valid paths (explored {paths_explored} total)")
        
        return result


# ============================================================================
# ENHANCED SEQUENCE VISUALIZER
# ============================================================================

class EnhancedSequenceVisualizer:
    """Enhanced visualizations that show actual sequential paths"""
    
    def __init__(self, graph):
        self.graph = graph
    
    def visualize_hierarchical_flow(self, output_file: str = None, 
                                    min_count: int = 1,
                                    figsize: Tuple[int, int] = (24, 16)):
        """
        Hierarchical layout that shows sequence flow from left to right
        """
        G = self.graph.build_networkx_graph(min_count)
        
        # Use hierarchical layout for better sequence visualization
        try:
            pos = nx.nx_agraph.graphviz_layout(G, prog='dot', args='-Grankdir=LR')
        except:
            # Fallback to multipartite layout if graphviz not available
            start_nodes = [n for n in G.nodes() if 
                          G.in_degree(n) == 0 or 'start' in n.lower()]
            
            depths = {}
            for node in G.nodes():
                if node in start_nodes:
                    depths[node] = 0
                else:
                    min_depth = float('inf')
                    for start in start_nodes:
                        try:
                            path = nx.shortest_path(G, start, node)
                            min_depth = min(min_depth, len(path) - 1)
                        except nx.NetworkXNoPath:
                            pass
                    depths[node] = min_depth if min_depth != float('inf') else 0
            
            subset_key = {node: depths.get(node, 0) for node in G.nodes()}
            for node in G.nodes():
                G.nodes[node]['subset'] = subset_key[node]
            
            pos = nx.multipartite_layout(G, subset_key='subset', align='horizontal')
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Node colors and sizes
        node_colors = [
            ActionSequenceGraph.TIER_COLORS.get(G.nodes[node]['tier'], '#CCCCCC') 
            for node in G.nodes()
        ]
        node_sizes = [max(G.nodes[node]['occurrences'] * 150, 500) for node in G.nodes()]
        
        # Draw nodes
        nx.draw_networkx_nodes(G, pos, 
                              node_color=node_colors,
                              node_size=node_sizes,
                              alpha=0.8,
                              ax=ax)
        
        # Draw labels
        labels = {
            node: ActionSequenceGraph.format_node_label(
                G.nodes[node]['action'],
                G.nodes[node]['occurrences'],
                G.nodes[node]['avg_duration'],
                max_length=25
            )
            for node in G.nodes()
        }
        
        nx.draw_networkx_labels(G, pos, labels, 
                               font_size=7,
                               font_weight='bold',
                               ax=ax)
        
        # Draw edges with varying thickness based on frequency
        edges = list(G.edges())
        weights = [G[u][v]['count'] for u, v in edges]
        max_weight = max(weights) if weights else 1
        
        edge_colors = [plt.cm.Blues(0.3 + 0.7 * (G[u][v]['count'] / max_weight)) for u, v in edges]
        edge_widths = [1 + (G[u][v]['count'] / max_weight) * 5 for u, v in edges]
        
        nx.draw_networkx_edges(G, pos,
                              width=edge_widths,
                              edge_color=edge_colors,
                              arrows=True,
                              arrowsize=20,
                              arrowstyle='->',
                              connectionstyle='arc3,rad=0.1',
                              ax=ax,
                              node_size=node_sizes)
        
        # Add edge labels
        edge_labels = {(u, v): f"{G[u][v]['count']}×" for u, v in edges}
        
        nx.draw_networkx_edge_labels(G, pos, edge_labels,
                                    font_size=8,
                                    font_color='darkblue',
                                    bbox=dict(boxstyle='round,pad=0.3', 
                                            facecolor='white', 
                                            edgecolor='none',
                                            alpha=0.7),
                                    ax=ax)
        
        # Legend
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', 
                      markerfacecolor=ActionSequenceGraph.TIER_COLORS['Component'], 
                      markersize=12, label='Component'),
            plt.Line2D([0], [0], marker='o', color='w',
                      markerfacecolor=ActionSequenceGraph.TIER_COLORS['Subtask'], 
                      markersize=12, label='Subtask'),
            plt.Line2D([0], [0], color=plt.cm.Blues(0.5), 
                      linewidth=3, label='Transition (thickness = frequency)')
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=11)
        
        ax.set_title(f'Action Sequence Flow (Hierarchical)\n{len(G.nodes())} nodes, {len(G.edges())} transitions',
                    fontsize=18, fontweight='bold', pad=20)
        ax.axis('off')
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"    Hierarchical flow saved to {output_file}")
        
        plt.close()
    
    def visualize_top_sequences(self, output_file: str = None,
                               top_n: int = 10,
                               figsize: Tuple[int, int] = (20, 12)):
        """
        Extract and visualize the most common complete sequences as paths
        """
        paths = self._extract_common_paths(max_length=8, top_n=top_n)
        
        if not paths:
            print(f"    ⚠️  No sequences found")
            print(f"    DEBUG: raw_sequences count = {len(self.graph.raw_sequences)}")
            return
        
        fig, ax = plt.subplots(figsize=figsize)
        
        colors = plt.cm.tab20(np.linspace(0, 1, top_n))
        
        y_offset = 0
        y_spacing = 1.5
        
        for idx, (path_nodes, count) in enumerate(paths):
            y = y_offset
            x_positions = list(range(len(path_nodes)))
            
            for i, (action, tier) in enumerate(path_nodes):
                # Draw node
                color = ActionSequenceGraph.TIER_COLORS.get(tier, '#CCCCCC')
                circle = plt.Circle((x_positions[i], y), 0.3, 
                                  color=color, alpha=0.8, zorder=3)
                ax.add_patch(circle)
                
                # Add label
                label = action if len(action) <= 20 else action[:17] + '...'
                ax.text(x_positions[i], y, label, 
                       ha='center', va='center',
                       fontsize=7, fontweight='bold',
                       zorder=4)
                
                # Draw arrow to next node
                if i < len(path_nodes) - 1:
                    ax.arrow(x_positions[i] + 0.35, y, 
                           0.3, 0,
                           head_width=0.15, head_length=0.1,
                           fc=colors[idx], ec=colors[idx],
                           alpha=0.6, zorder=2)
            
            # Add sequence label
            ax.text(-0.8, y, f"#{idx+1}\n(n={count})", 
                   ha='right', va='center',
                   fontsize=9, fontweight='bold',
                   color=colors[idx])
            
            y_offset -= y_spacing
        
        ax.set_xlim(-1.5, max([len(p[0]) for p in paths]) + 0.5)
        ax.set_ylim(y_offset, 1)
        ax.axis('off')
        
        ax.set_title(f'Top {len(paths)} Most Common Action Sequences',
                    fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"    Top sequences saved to {output_file}")
        
        plt.close()
    
    def _extract_common_paths(self, max_length: int = 8, top_n: int = 10):
        """Extract common sequential paths from actual recorded sequences"""
        
        if not hasattr(self.graph, 'raw_sequences'):
            print("    ⚠️  Graph does not have raw_sequences attribute")
            return []
        
        if not self.graph.raw_sequences:
            print("    ⚠️  No raw sequences stored in graph")
            return []
        
        print(f"    DEBUG: Processing {len(self.graph.raw_sequences)} raw sequences")
        
        path_counter = Counter()
        
        for sequence in self.graph.raw_sequences:
            for length in range(3, min(len(sequence) + 1, max_length + 1)):
                for i in range(len(sequence) - length + 1):
                    sub_seq = tuple(sequence[i:i+length])
                    path_counter[sub_seq] += 1
        
        print(f"    DEBUG: Found {len(path_counter)} unique subsequences")
        
        if path_counter:
            most_common = path_counter.most_common(1)[0]
            print(f"    DEBUG: Most common subsequence appears {most_common[1]} times")
        
        return path_counter.most_common(top_n)
    
    def create_sankey_diagram(self, output_file: str = None,
                             figsize: Tuple[int, int] = (16, 10)):
        """
        Create a Sankey diagram showing flow between actions
        Requires plotly
        """
        try:
            import plotly.graph_objects as go
        except ImportError:
            print("    ⚠️  Plotly not installed, skipping Sankey diagram")
            return
        
        # Build node list
        node_labels = []
        node_dict = {}
        for idx, (action, tier) in enumerate(self.graph.nodes.keys()):
            label = f"{action} ({tier})"
            node_labels.append(label)
            node_dict[(action, tier)] = idx
        
        # Build links
        source = []
        target = []
        value = []
        colors = []
        
        for (from_action, from_tier, to_action, to_tier), transition in self.graph.edges.items():
            source.append(node_dict[(from_action, from_tier)])
            target.append(node_dict[(to_action, to_tier)])
            value.append(transition.count)
            
            if from_tier == 'Component':
                colors.append('rgba(78, 205, 196, 0.4)')
            else:
                colors.append('rgba(255, 107, 107, 0.4)')
        
        fig = go.Figure(data=[go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=node_labels,
                color=['#4ECDC4' if 'Component' in l else '#FF6B6B' for l in node_labels]
            ),
            link=dict(
                source=source,
                target=target,
                value=value,
                color=colors
            )
        )])
        
        fig.update_layout(
            title_text="Action Sequence Flow (Sankey Diagram)",
            font_size=10,
            height=figsize[1] * 100,
            width=figsize[0] * 100
        )
        
        if output_file:
            html_file = output_file.replace('.png', '.html')
            fig.write_html(html_file)
            print(f"    Sankey diagram saved to {html_file}")


# ============================================================================
# STAGE 1 PIPELINE
# ============================================================================

class Stage1Pipeline:
    """Main pipeline for Stage 1: Parse & Extract Component Graphs"""
    
    def __init__(self, graph_level: str = 'both'):
        graph_level_normalized = graph_level.strip().lower()
        if graph_level_normalized not in {'both', 'component', 'subtask'}:
            raise ValueError("graph_level must be one of: 'both', 'component', 'subtask'")

        self.graph_level = graph_level_normalized
        self.action_sequences = []
        self.task_graphs: Dict[str, ActionSequenceGraph] = {}
        self.task_constraint_loaders: Dict[str, ConstraintLoader] = {}
        self.combined_graph = None 
        

    def is_valid_value(self, value) -> bool:
        """Check if a value is valid (not NaN, not empty)"""
        if pd.isna(value):
            return False
        if value is None:
            return False
        str_value = str(value).strip()
        if not str_value or str_value.lower() in ['nan', 'none', '']:
            return False
        return True

    def process_csv_file(self, csv_file: str, task_name: str) -> ActionSequence:
        """Process a single CSV file and extract annotations based on configured graph level"""
        df = read_csv_with_fallback_encoding(csv_file)
        df.columns = df.columns.str.strip()
        
        # Find column names (flexible matching)
        subtask_col = None
        component_col = None
        
        for col in df.columns:
            col_lower = col.lower()
            if 'subtask' in col_lower and 'component' not in col_lower:
                subtask_col = col
            elif 'component' in col_lower or 'subtask_component' in col_lower:
                component_col = col
        
        # Build component annotations
        annotations = []

        def add_annotation(tier: str, value: str, start_time: float, end_time: float, duration: float, annotation_id: str):
            annotations.append(Annotation(
                tier=tier,
                start_time=start_time,
                end_time=end_time,
                duration=duration,
                value=value,
                annotation_id=annotation_id
            ))
        
        for idx, row in df.iterrows():
            try:
                start_time = float(row['Begin Time - ss.msec'])
                end_time = float(row['End Time - ss.msec'])
                duration = float(row['Duration - ss.msec'])
            except (ValueError, KeyError):
                continue

            has_component = bool(component_col and component_col in row.index and self.is_valid_value(row[component_col]))
            has_subtask = bool(subtask_col and subtask_col in row.index and self.is_valid_value(row[subtask_col]))

            if self.graph_level == 'component':
                if has_component:
                    add_annotation(
                        tier='Component',
                        value=str(row[component_col]).strip(),
                        start_time=start_time,
                        end_time=end_time,
                        duration=duration,
                        annotation_id=f"component_{idx}"
                    )
                continue

            if self.graph_level == 'subtask':
                if has_subtask:
                    add_annotation(
                        tier='Subtask',
                        value=str(row[subtask_col]).strip(),
                        start_time=start_time,
                        end_time=end_time,
                        duration=duration,
                        annotation_id=f"subtask_{idx}"
                    )
                continue

            # both: keep existing priority behavior
            if has_component:
                add_annotation(
                    tier='Component',
                    value=str(row[component_col]).strip(),
                    start_time=start_time,
                    end_time=end_time,
                    duration=duration,
                    annotation_id=f"component_{idx}"
                )
                continue

            if has_subtask:
                add_annotation(
                    tier='Subtask',
                    value=str(row[subtask_col]).strip(),
                    start_time=start_time,
                    end_time=end_time,
                    duration=duration,
                    annotation_id=f"subtask_{idx}"
                )
        
        # Add to task-specific graph
        if annotations:
            self.task_graphs[task_name].add_sequence(annotations)
        
        total_duration = df['End Time - ss.msec'].max() if not df.empty else 0
        
        sequence = ActionSequence(
            task_name=task_name,
            csv_file=csv_file,
            component_annotations=annotations,
            total_duration=total_duration
        )
        
        self.action_sequences.append(sequence)
        return sequence

    def process_directory(self, base_directory: str):
        """Process all task folders in the base directory"""
        print(f"\n🔍 Checking directory: {base_directory}")
        base_path = Path(base_directory)
        
        if not base_path.exists():
            raise FileNotFoundError(f"❌ Directory not found: {base_directory}")
        
        # Find all task folders
        task_folders = sorted([d for d in base_path.iterdir() if d.is_dir() and d.name.startswith('Task')])
        
        if not task_folders:
            print(f"⚠️  No task folders found in {base_directory}")
            return
        
        print(f"✓ Found {len(task_folders)} task folder(s): {[f.name for f in task_folders]}")
        
        for task_folder in task_folders:
            task_name = task_folder.name
            print(f"\n📁 Processing {task_name}...")

             # Look for task-specific constraints file
            constraint_file = task_folder / 'constraints.txt'
            if constraint_file.exists():
                print(f"  ✓ Found constraints file: {constraint_file}")
                constraint_loader = ConstraintLoader(str(constraint_file))
            else:
                print(f"  ℹ️  No constraints file found, proceeding without constraints")
                constraint_loader = ConstraintLoader()  # Empty constraints
            
            # Store the constraint loader for this task
            self.task_constraint_loaders[task_name] = constraint_loader
            
            # Create task-specific graph with its constraints
            self.task_graphs[task_name] = ActionSequenceGraph(constraint_loader)


            csv_files = list(task_folder.glob('*.csv'))
            
            if not csv_files:
                print(f"  ⚠️  No CSV files found in {task_folder}")
                continue
            
            print(f"  ✓ Found {len(csv_files)} CSV file(s)")
            
            for csv_file in csv_files:
                try:
                    print(f"    Processing: {csv_file.name}")
                    self.process_csv_file(str(csv_file), task_name)
                except Exception as e:
                    print(f"    ❌ Error processing {csv_file.name}: {e}")
                    import traceback
                    traceback.print_exc()
    
    def create_combined_graph(self):
        """Create combined graph after all tasks are processed"""
        print(f"\n🔗 Creating combined graph (no constraints)...")
        # Combined graph has no constraints since tasks may have different rules
        self.combined_graph = ActionSequenceGraph(ConstraintLoader())
        
        # Add all sequences to combined graph
        for sequence in self.action_sequences:
            self.combined_graph.add_sequence(sequence.component_annotations)
        
        print(f"  ✓ Combined graph created: {len(self.combined_graph.nodes)} nodes, {len(self.combined_graph.edges)} edges")

    def export_results(self, output_dir: str, generate_basic_viz: bool = False):
        """Export all extracted data including graphs to JSON files
        
        Args:
            output_dir: Directory to save outputs
            generate_basic_viz: If True, generates the basic (non-hierarchical) graph visualization
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Export individual task results
        for task_name, graph in self.task_graphs.items():
            task_output_path = output_path / task_name
            task_output_path.mkdir(exist_ok=True)
            
            print(f"\n📊 Exporting {task_name}...")
            
            # Export graph data
            with open(task_output_path / 'component_graph.json', 'w') as f:
                json.dump(graph.export_to_dict(), f, indent=2)
            
            with open(task_output_path / 'action_names.txt', 'w') as f:
                components = [action for (action, tier) in graph.nodes.keys() if tier == 'Component']
                subtasks = [action for (action, tier) in graph.nodes.keys() if tier == 'Subtask']
                
                f.write(f"COMPONENTS ({len(components)})\n")
                for action in sorted(components):
                    f.write(f"  {action}\n")
                f.write(f"\nSUBTASKS ({len(subtasks)})\n")
                for action in sorted(subtasks):
                    f.write(f"  {action}\n")
            
            # Generate basic visualization if requested
            if generate_basic_viz:
                safe_export(
                    graph.visualize_graph,
                    'component_graph.png',
                    output_file=str(task_output_path / 'component_graph.png'),
                    min_count=1,
                    figsize=(25, 20)
                )
            
            print(f"  ✓ Exported to {task_output_path}")
            print(f"    - Nodes: {len(graph.nodes)}, Edges: {len(graph.edges)}")
        
        # Export combined results
        combined_path = output_path / 'combined'
        combined_path.mkdir(exist_ok=True)
        
        print(f"\n📊 Exporting combined results...")
        
        # Export sequences summary
        sequences_data = []
        for seq in self.action_sequences:
            sequences_data.append({
                'task_name': seq.task_name,
                'csv_file': seq.csv_file,
                'total_duration': seq.total_duration,
                'num_components': len(seq.component_annotations)
            })
        
        with open(combined_path / 'action_sequences.json', 'w') as f:
            json.dump(sequences_data, f, indent=2)
        
        # Export combined graph
        with open(combined_path / 'component_graph.json', 'w') as f:
            json.dump(self.combined_graph.export_to_dict(), f, indent=2)
        
        # Generate combined basic visualization if requested
        if generate_basic_viz:
            safe_export(
                self.combined_graph.visualize_graph,
                'combined component_graph.png',
                output_file=str(combined_path / 'component_graph.png'),
                min_count=1,
                figsize=(30, 25)
            )
        
        print(f"  ✓ Exported to {combined_path}")
        print(f"    - Nodes: {len(self.combined_graph.nodes)}, Edges: {len(self.combined_graph.edges)}")
    
    def export_enhanced_visualizations(self, output_dir: str, 
                                      hierarchical: bool = True,
                                      top_sequences: bool = True,
                                      sankey: bool = True):
        """Export enhanced sequence visualizations
        
        Args:
            output_dir: Directory to save outputs
            hierarchical: If True, generates hierarchical flow visualization
            top_sequences: If True, generates top sequences visualization
            sankey: If True, generates Sankey diagram (requires plotly)
        """
        output_path = Path(output_dir)
        
        # For each task
        for task_name, graph in self.task_graphs.items():
            task_output_path = output_path / task_name
            task_output_path.mkdir(exist_ok=True)
            
            print(f"\n📊 Creating enhanced visualizations for {task_name}...")
            visualizer = EnhancedSequenceVisualizer(graph)
            
            # Hierarchical flow
            if hierarchical:
                safe_export(
                    visualizer.visualize_hierarchical_flow,
                    'hierarchical flow',
                    output_file=str(task_output_path / 'sequence_flow_hierarchical.png'),
                    min_count=1
                )
            
            # Top sequences
            if top_sequences:
                safe_export(
                    visualizer.visualize_top_sequences,
                    'top sequences',
                    output_file=str(task_output_path / 'top_sequences.png'),
                    top_n=10
                )
            
            # Sankey
            if sankey:
                safe_export(
                    visualizer.create_sankey_diagram,
                    'Sankey diagram',
                    output_file=str(task_output_path / 'sequence_sankey.png')
                )
        
        # Combined visualizations
        combined_path = output_path / 'combined'
        combined_path.mkdir(exist_ok=True)
        
        print(f"\n📊 Creating enhanced visualizations for combined data...")
        visualizer = EnhancedSequenceVisualizer(self.combined_graph)
        
        if hierarchical:
            safe_export(
                visualizer.visualize_hierarchical_flow,
                'combined hierarchical flow',
                output_file=str(combined_path / 'sequence_flow_hierarchical.png'),
                min_count=2
            )
        
        if top_sequences:
            safe_export(
                visualizer.visualize_top_sequences,
                'combined top sequences',
                output_file=str(combined_path / 'top_sequences.png'),
                top_n=15
            )
        
        if sankey:
            safe_export(
                visualizer.create_sankey_diagram,
                'combined Sankey diagram',
                output_file=str(combined_path / 'sequence_sankey.png')
            )
    
    def export_top_sequences_to_file(self, output_dir: str, top_n: int = 20):
        """Export top N sequences to text files for easy reading
        
        Args:
            output_dir: Directory to save outputs
            top_n: Number of top sequences to export
        """
        output_path = Path(output_dir)
        
        # For each task
        for task_name, graph in self.task_graphs.items():
            task_output_path = output_path / task_name
            task_output_path.mkdir(exist_ok=True)
            
            visualizer = EnhancedSequenceVisualizer(graph)
            paths = visualizer._extract_common_paths(max_length=999, top_n=top_n)
            
            if paths:
                with open(task_output_path / 'top_sequences.txt', 'w') as f:
                    f.write(f"Top {len(paths)} Most Common Sequences for {task_name}\n")
                    f.write("=" * 80 + "\n\n")
                    
                    for idx, (path_nodes, count) in enumerate(paths, 1):
                        f.write(f"#{idx} - Occurred {count} times - Length: {len(path_nodes)}\n")
                        f.write("-" * 80 + "\n")
                        for i, (action, tier) in enumerate(path_nodes, 1):
                            f.write(f"  {i}. [{tier}] {action}\n")
                        f.write("\n")
                
                print(f"  ✓ Exported top {len(paths)} sequences to {task_output_path / 'top_sequences.txt'}")
        
        # Combined sequences
        combined_path = output_path / 'combined'
        combined_path.mkdir(exist_ok=True)
        
        visualizer = EnhancedSequenceVisualizer(self.combined_graph)
        paths = visualizer._extract_common_paths(max_length=999, top_n=top_n)
        
        if paths:
            with open(combined_path / 'top_sequences.txt', 'w') as f:
                f.write(f"Top {len(paths)} Most Common Sequences (All Tasks Combined)\n")
                f.write("=" * 80 + "\n\n")
                
                for idx, (path_nodes, count) in enumerate(paths, 1):
                    f.write(f"#{idx} - Occurred {count} times - Length: {len(path_nodes)}\n")
                    f.write("-" * 80 + "\n")
                    for i, (action, tier) in enumerate(path_nodes, 1):
                        f.write(f"  {i}. [{tier}] {action}\n")
                    f.write("\n")
            
            print(f"  ✓ Exported top {len(paths)} combined sequences to {combined_path / 'top_sequences.txt'}")
        
    def print_summary(self):
        """Print a summary of extracted data"""
        print("\n" + "="*60)
        print("STAGE 1: COMPONENT GRAPH EXTRACTION - SUMMARY")
        print("="*60)
        
        print(f"\n🎥 Action Sequences: {len(self.action_sequences)}")
        print(f"📁 Tasks Processed: {len(self.task_graphs)}")
        
        for task_name, graph in sorted(self.task_graphs.items()):
            print(f"\n🔗 {task_name}:")
            print(f"  • Nodes: {len(graph.nodes)}")
            print(f"  • Edges: {len(graph.edges)}")
            print(f"  • Sequences: {graph.sequences_processed}")
            print(f"  • Raw sequences: {len(graph.raw_sequences)}")
        
        print(f"\n🔗 Combined Graph (all tasks):")
        print(f"  • Nodes: {len(self.combined_graph.nodes)}")
        print(f"  • Edges: {len(self.combined_graph.edges)}")
        print(f"  • Sequences: {self.combined_graph.sequences_processed}")
        print(f"  • Raw sequences: {len(self.combined_graph.raw_sequences)}")
        
        if self.combined_graph.edges:
            print(f"\n🔝 Top 10 Most Common Transitions:")
            top_paths = self.combined_graph.get_most_common_paths(10)
            for (from_action, from_tier, to_action, to_tier), transition in top_paths:
                stats = transition.get_stats()
                print(f"  • [{from_tier}] {from_action} → [{to_tier}] {to_action}")
                print(f"    Count: {stats['count']}, Avg Duration: {stats['mean']:.2f}s")
    
    def export_valid_paths_to_file(self, output_dir: str, max_paths: int = 100, min_frequency: int = 1):
        """Export all valid paths from start to end to text files
        
        Args:
            output_dir: Directory to save outputs
            max_paths: Maximum number of paths to export
            min_frequency: Minimum edge frequency to consider
        """
        output_path = Path(output_dir)
        
        # For each task
        for task_name, graph in self.task_graphs.items():
            task_output_path = output_path / task_name
            task_output_path.mkdir(exist_ok=True)
            
            print(f"\n🔍 Finding valid paths for {task_name}...")
            paths = graph.find_all_valid_paths(max_paths=max_paths, min_frequency=min_frequency)
            
            if paths:
                with open(task_output_path / 'valid_paths_start_to_end.txt', 'w') as f:
                    f.write(f"Valid Paths from Start to End for {task_name}\n")
                    f.write(f"Total paths found: {len(paths)}\n")
                    f.write("Sorted by frequency (most common first)\n")
                    f.write("=" * 80 + "\n\n")
                    
                    for idx, (path_nodes, min_freq, avg_freq) in enumerate(paths, 1):
                        f.write(f"Path #{idx}\n")
                        f.write(f"  Bottleneck Frequency: {min_freq} occurrences\n")
                        f.write(f"  Average Edge Frequency: {avg_freq:.1f}\n")
                        f.write(f"  Path Length: {len(path_nodes)} steps\n")
                        f.write("-" * 80 + "\n")
                        for i, (action, tier) in enumerate(path_nodes, 1):
                            f.write(f"  {i}. [{tier}] {action}\n")
                        f.write("\n")
                
                print(f"  ✓ Exported {len(paths)} valid paths to {task_output_path / 'valid_paths_start_to_end.txt'}")
            else:
                print(f"  ⚠️  No valid paths found for {task_name}")
        
        # Combined paths
        combined_path = output_path / 'combined'
        combined_path.mkdir(exist_ok=True)
        
        print(f"\n🔍 Finding valid paths for combined data...")
        paths = self.combined_graph.find_all_valid_paths(max_paths=max_paths, min_frequency=min_frequency)
        
        if paths:
            with open(combined_path / 'valid_paths_start_to_end.txt', 'w') as f:
                f.write(f"Valid Paths from Start to End (All Tasks Combined)\n")
                f.write(f"Total paths found: {len(paths)}\n")
                f.write("Sorted by frequency (most common first)\n")
                f.write("=" * 80 + "\n\n")
                
                for idx, (path_nodes, min_freq, avg_freq) in enumerate(paths, 1):
                    f.write(f"Path #{idx}\n")
                    f.write(f"  Bottleneck Frequency: {min_freq} occurrences\n")
                    f.write(f"  Average Edge Frequency: {avg_freq:.1f}\n")
                    f.write(f"  Path Length: {len(path_nodes)} steps\n")
                    f.write("-" * 80 + "\n")
                    for i, (action, tier) in enumerate(path_nodes, 1):
                        f.write(f"  {i}. [{tier}] {action}\n")
                    f.write("\n")
            
            print(f"  ✓ Exported {len(paths)} valid paths to {combined_path / 'valid_paths_start_to_end.txt'}")
        else:
            print(f"  ⚠️  No valid paths found for combined data")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("="*60)
    print("STAGE 1 PIPELINE - COMPONENT GRAPH EXTRACTION")
    print("="*60)
    
    # =========================
    # CONFIGURATION
    # =========================
    base_directory = 'Final_processing/Redone_Actions_by_Task'
    output_directory = './Final_processing/Stage1_Results/component_only'
    GRAPH_LEVEL = 'component'  # options: 'both', 'component', 'subtask'
    
    # Visualization options
    GENERATE_BASIC_GRAPH = False         # Set to True for basic spring/circular layout graphs
    GENERATE_HIERARCHICAL = True         # Set to True for hierarchical flow diagrams
    GENERATE_TOP_SEQUENCES = True        # Set to True for top sequences visualization
    GENERATE_SANKEY = True             # Set to True for Sankey diagrams (requires plotly)
    
    # =========================
    # EXECUTION
    # =========================
    try:
        # Initialize pipeline
        pipeline = Stage1Pipeline(graph_level=GRAPH_LEVEL)
        
        # Process all task folders
        pipeline.process_directory(base_directory)

        pipeline.create_combined_graph()
        
        # Print summary
        pipeline.print_summary()
        
        # Export results
        pipeline.export_results(output_directory, generate_basic_viz=GENERATE_BASIC_GRAPH)
        
        # Export enhanced visualizations
        pipeline.export_enhanced_visualizations(
            output_directory,
            hierarchical=GENERATE_HIERARCHICAL,
            top_sequences=GENERATE_TOP_SEQUENCES,
            sankey=GENERATE_SANKEY
        )
        pipeline.export_top_sequences_to_file(output_directory, top_n=20)
        pipeline.export_valid_paths_to_file(output_directory, max_paths=100, min_frequency=1)
        
        print("\n✅ Stage 1 complete!")
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
        print(f"\n📝 To use this script, you need CSV files in: {base_directory}/Task1/, {base_directory}/Task2/, etc.")
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()