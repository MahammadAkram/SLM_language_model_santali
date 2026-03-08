import unicodedata
import sys

# Usage: python normalize.py input_file.txt > output_file.txt

input_file = sys.argv[1]

with open(input_file, 'r', encoding='utf-8') as f:
    for line in f:
        # Normalize the line to NFC form
        normalized_line = unicodedata.normalize('NFC', line)
        print(normalized_line, end='')
