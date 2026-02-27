import os
import csv
from pathlib import Path

def format_time_hhmmss(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"

def detect_encoding(file_path):
    encodings = ['utf-8', 'utf-16', 'utf-16-le', 'utf-16-be', 'latin-1', 'cp1252']
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                f.read()
            return encoding
        except (UnicodeDecodeError, UnicodeError):
            continue
    return 'utf-8'

def add_start_end_states(input_file, output_file=None):
    encoding = detect_encoding(input_file)
    with open(input_file, 'r', encoding=encoding) as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    if not rows:
        return

    subtask_component_col = next(
        (col for col in fieldnames if col.lower() == 'subtask_component'),
        None
    )
    if not subtask_component_col:
        return

    # Read the task name from the first row
    task_name = rows[0].get('Task', '').strip()

    last_end_time = float(rows[-1]['End Time - ss.msec'])

    start_row = {
        'Begin Time - hh:mm:ss.ms': '00:00:00.000',
        'Begin Time - ss.msec': '0.0',
        'End Time - hh:mm:ss.ms': '00:00:00.000',
        'End Time - ss.msec': '0.0',
        'Duration - hh:mm:ss.ms': '00:00:00.000',
        'Duration - ss.msec': '0.0',
        'Task': task_name,
        'Subtask': 'Initial_State',
        subtask_component_col: 'Start'
    }

    end_row = {
        'Begin Time - hh:mm:ss.ms': format_time_hhmmss(last_end_time),
        'Begin Time - ss.msec': str(last_end_time),
        'End Time - hh:mm:ss.ms': format_time_hhmmss(last_end_time),
        'End Time - ss.msec': str(last_end_time),
        'Duration - hh:mm:ss.ms': '00:00:00.000',
        'Duration - ss.msec': '0.0',
        'Task': task_name,
        'Subtask': 'Final_State',
        subtask_component_col: 'End'
    }

    all_rows = [start_row] + rows + [end_row]

    output_path = output_file if output_file else input_file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

def process_directory(input_directory, output_directory, overwrite=False):
    input_directory = Path(input_directory)
    output_directory = Path(output_directory)
    unclassified = []

    for root, dirs, files in os.walk(input_directory):
        rel_root = Path(root).relative_to(input_directory)
        target_root = output_directory / rel_root
        target_root.mkdir(parents=True, exist_ok=True)

        for file in files:
            if not file.lower().endswith('.csv'):
                continue

            input_file = Path(root) / file
            output_file = input_file if overwrite else target_root / f"{input_file.stem}_with_states.csv"

            try:
                add_start_end_states(input_file, output_file)
            except Exception as e:
                unclassified.append(str(input_file))
                print(f"Failed to process {input_file}: {e}")

    if unclassified:
        with open(output_directory / "unclassified_files.txt", "w") as f:
            for path in unclassified:
                f.write(path + "\n")

    print("Processing complete.")

# Example usage
process_directory('./Actions_by_Task', './Final_processing/Redone_Actions_by_Task', overwrite=False)
