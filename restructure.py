import os
import re
import shutil

# Paths
source_dir = "./Actions"           # downloaded Actions folder
target_dir = "./Actions_by_Task"   # new reorganized folder
log_file = "unclassified_files.txt"

# Regex patterns to capture task number
patterns = [
    re.compile(r"[Tt]ask(\d+)"),                # Task1.csv or task1-1.csv
    re.compile(r"\d+-\d+-(\d+)")               # 3-1-4_2_rgb.csv -> 4 is task
]

unclassified = []

# Walk through all files in source_dir
for root, dirs, files in os.walk(source_dir):
    for file in files:
        file_path = os.path.join(root, file)
        task_number = None

        # Try matching each pattern
        for pattern in patterns:
            match = pattern.search(file)
            if match:
                task_number = match.group(1)
                break

        if task_number:
            # Create target folder
            task_folder = os.path.join(target_dir, f"Task{task_number}")
            os.makedirs(task_folder, exist_ok=True)

            # Copy file
            shutil.copy(file_path, task_folder)
        else:
            unclassified.append(file_path)

# Write unclassified files
if unclassified:
    with open(log_file, "w") as f:
        for path in unclassified:
            f.write(path + "\n")

print("Restructuring complete.")
print(f"Unclassified files logged to {log_file}" if unclassified else "All files classified.")
