# Usage: python list_files.py <meat_dataset_folder> <poultry_dataset_folder>
# Writes file_names.csv (dataset, split, file name). Reads names only, no images.
import os, sys, csv
rows = []
for ds, root, splits in (('meat', sys.argv[1], ('train', 'test')), ('poultry', sys.argv[2], ('training', 'validation'))):
    for sp in splits:
        for f in sorted(os.listdir(os.path.join(root, sp))):
            rows.append((ds, sp, f))
csv.writer(open('file_names.csv', 'w', newline='')).writerows([('dataset', 'split', 'file')] + rows)
print(len(rows), 'files written to file_names.csv')
