import os
import random

def sample_file_by_size(input_filepath, output_filepath, target_size_gb):
    """
    Samples lines from a file to create a new file of a specific target size.

    Args:
        input_filepath (str): The path to the input file.
        output_filepath (str): The path to save the sampled output file.
        target_size_gb (float): The desired size of the output file in gigabytes.
    """
    if not os.path.exists(input_filepath):
        print(f"Error: Input file '{input_filepath}' not found.")
        return

    # Convert target size from GB to bytes for calculations
    target_size_bytes = target_size_gb * 1024 * 1024 * 1024

    # Get the total size of the input file
    input_size_bytes = os.path.getsize(input_filepath)

    # Calculate the sampling ratio
    # If the input file is smaller than the target size, just copy it
    if input_size_bytes <= target_size_bytes:
        print(f"Input file '{input_filepath}' is smaller than the target size. Copying the entire file.")
        with open(input_filepath, 'rb') as f_in, open(output_filepath, 'wb') as f_out:
            f_out.write(f_in.read())
        return

    # Read all lines into memory and shuffle them to simulate a true random sample.
    # We must do this to get a truly random sample.
    with open(input_filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    random.shuffle(lines)

    # Write lines to the output file until the target size is reached
    current_size = 0
    with open(output_filepath, 'w', encoding='utf-8') as f_out:
        for line in lines:
            line_size = len(line.encode('utf-8'))
            if current_size + line_size <= target_size_bytes:
                f_out.write(line)
                current_size += line_size
            else:
                break
    print(f"Successfully sampled '{input_filepath}' to '{output_filepath}'. Final size: {current_size / (1024*1024*1024):.2f} GB")

if __name__ == "__main__":
    # Define the files and their desired sizes
    files_to_sample = {
        'en.txt': 0.9,
        'tel.txt': 1.8,
        'sat.txt': 0.3
    }

    # Base directory for the files (modify this if needed)
    base_dir = './'

    for filename, size_gb in files_to_sample.items():
        input_path = os.path.join(base_dir, filename)
        output_path = os.path.join(base_dir, f'sampled_{filename}')
        sample_file_by_size(input_path, output_path, size_gb)