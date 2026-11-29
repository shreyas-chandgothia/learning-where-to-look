"""Turn the raw Blade30 annotations into the severity matrix used by E6 (written by Arjun Panwar).

Usage (from the repository root):
    python experiments/e6_turbine/extract_severity.py PATH/TO/folder_containing_Blade_1_Blade_2_...

For every blade we:
  1. order its images by the leading number in the file name (image 0 = tip, last image = root),
  2. cut the blade into NSEG equal segments by normalized image position,
  3. give every defect label a severity 0-5 (table SEV below; labels not listed, e.g. markings,
     serration, lightning-protection "OK", count as 0),
  4. set a segment's value to the maximum severity of any label in its images.

Output: data/blade30/severity_matrix.csv  (rows = blades, columns = segments, segment 0 = tip, last = root;
turbine.py converts to root-first order). E6 runs from this small file; the raw dataset is not needed again.
The severity scale is OUR choice, not part of Blade30.
"""
import argparse, collections, csv, glob, json, os

NSEG = 10
SEV = {
    'leading edge;erosion;eroded tip': 5,
    'leading edge;erosion;continuous or deep': 4,
    'leading edge;erosion;spotty or laminate': 3,
    'trailing edge;crack;superficial': 3,
    'add-on;lps;worn or burnt': 3,
    'leading edge;erosion;coating or lep only': 2,
    'surface;contamination;dirt': 1,
    'surface;contamination;other': 1,
}


def blade_dirs(root):
    out = glob.glob(os.path.join(root, 'Blade_*'))
    return sorted(out, key=lambda p: int(os.path.basename(p).split('_')[1]))


def image_folder(blade_dir):
    subs = [d for d in glob.glob(os.path.join(blade_dir, '*')) if os.path.isdir(d)
            and any(f.endswith('.jpg') for f in os.listdir(d))]
    return subs[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset_dir')
    ap.add_argument('--nseg', type=int, default=NSEG)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'blade30', 'severity_matrix.csv'))
    a = ap.parse_args()

    rows, inventory, unknown = [], collections.Counter(), collections.Counter()
    for bd in blade_dirs(a.dataset_dir):
        folder = image_folder(bd)
        idx = sorted(int(f.split('_')[0]) for f in os.listdir(folder) if f.endswith('.jpg'))
        lo, hi = idx[0], idx[-1]
        v = [0] * a.nseg
        for jf in glob.glob(os.path.join(folder, '*.json')):
            k = int(os.path.basename(jf).split('_')[0])
            seg = min(a.nseg - 1, int((k - lo) / (hi - lo + 1e-9) * a.nseg))
            for sh in json.load(open(jf))['shapes']:
                lab = sh['label'].lower()
                inventory[lab] += 1
                if lab in SEV:
                    v[seg] = max(v[seg], SEV[lab])
                else:
                    unknown[lab] += 1
        rows.append([os.path.basename(bd)] + v)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['blade'] + [f'seg{i}' + ('_tip' if i == 0 else '_root' if i == a.nseg - 1 else '') for i in range(a.nseg)])
        w.writerows(rows)
    print(f'wrote {a.out}: {len(rows)} blades x {a.nseg} segments')
    print('\nlabel inventory (count, label, severity):')
    for lab, c in inventory.most_common():
        print(f'  {c:3d}  {lab:45s} {SEV.get(lab, 0)}')
    print('\n(labels with severity 0 are treated as benign: markings, serration, LPS ok, VG, ...)')


if __name__ == '__main__':
    main()
