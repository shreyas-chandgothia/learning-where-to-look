# Data

Nothing from Blade30 is committed, because the dataset states no license.

- **Blade30:** turbine-blade images with graded damage polygons, from https://github.com/cong-yang/Blade30. Download blades 1–15 with their annotations, then run:

  ```bash
  python experiments/e6_turbine/extract_severity.py PATH/TO/folder_with_Blade_1_Blade_2_...
  ```

  This writes `data/blade30/severity_matrix.csv` (15 blades × 10 stretches, worst damage severity on our 0–5 scale, tip first). Everything in E6 runs from that file.
