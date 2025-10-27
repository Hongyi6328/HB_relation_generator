import csv
import re
import glob


def convert_logs_to_csv(input_pattern_list, output_filename):
    all_data = []
    current_chunk_data = {}
    pattern = re.compile(r'^\s*([^=]+?)\s*=\s*(.+?)\s*$')


    with open('temp.txt', 'r') as f:
        for line in f:
            if '^^^^RESULT^^^^' in line:
                if current_chunk_data:
                    all_data.append(current_chunk_data)
                current_chunk_data = {}
            else:
                match = pattern.match(line)
                if match:
                    key = match.group(1)
                    value = match.group(2)

                    if key == 'similarity_threshold':
                        value = value.strip('()').replace(' ', '')

                    current_chunk_data[key] = value

    if current_chunk_data:
        all_data.append(current_chunk_data)

    if not all_data:
        print("No data was parsed. Check your input files and the '^^^^RESULT^^^^' separator.")
        return

    all_headers = set()
    for chunk in all_data:
        all_headers.update(chunk.keys())

    sorted_headers = sorted(list(all_headers))

    try:
        with open(output_filename, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=sorted_headers)
            writer.writeheader()
            writer.writerows(all_data)

        print(f"\n✅ Success! Converted {len(all_data)} chunks into '{output_filename}'.")

        print("\n--- CSV Output Preview (first 5 rows) ---")
        with open(output_filename, 'r') as f:
            for i, line in enumerate(f):
                if i > 5:
                    break
                print(line.strip())

    except PermissionError:
        print(f"\n❌ Error: Could not write to '{output_filename}'.")
        print("Please make sure the file is not open in another program (like Excel).")
    except Exception as e:
        print(f"\n❌ An unexpected error occurred: {e}")


if __name__ == "__main__":
    files_to_process = ['*.log', '*.txt']

    convert_logs_to_csv(files_to_process, "")
