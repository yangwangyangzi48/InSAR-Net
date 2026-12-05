linux版本马上上线...

Weight files
https://pan.baidu.com/s/1_BMKAQ1N3kJ-o88NAeU_2w 提取码: ywyw 
# InSAR-NetV4

> **Non-Commercial Use Only**  
> This codebase and pre-trained model are provided strictly for academic research and educational purposes. **Any commercial use is strictly prohibited.**

## Authors & Citation

- **Authors**: Wang Yang, Yi He, Juan M. Lopez-Sanchez, Qing Zhu, Alejandro Mestre-Quereda, Lifeng Zhang, Wenhui Wang, Youdong Chen
- **Title**: *Integrating physical modeling and data-driven learning: A DCNN for InSAR phase filtering and applications*
- **Journal**: *ISPRS Journal of Photogrammetry and Remote Sensing*, 2026, 239: 605–631
- **DOI**: [10.1016/j.isprsjprs.2026.06.027](https://doi.org/10.1016/j.isprsjprs.2026.06.027)

If you use this codebase or method in your research or project, please cite the paper above:

```bibtex
@article{yang2026insarnet,
  title   = {Integrating physical modeling and data-driven learning: A DCNN for InSAR phase filtering and applications},
  author  = {Yang, Wang and He, Yi and Lopez-Sanchez, Juan M. and Zhu, Qing and Mestre-Quereda, Alejandro and Zhang, Lifeng and Wang, Wenhui and Chen, Youdong},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  volume  = {239},
  pages   = {605--631},
  year    = {2026},
  month   = {sep},
  doi     = {10.1016/j.isprsjprs.2026.06.027}
}
```

## Supported Input Formats

`Predict.py` supports two mutually exclusive input modes:

### 1. Real-Valued Wrapped Phase Files (Positional `INPUT`)

Pass one or more noisy wrapped phase files (in radians, at least `2×2` pixels, real-valued):

```bash
python Predict.py <INPUT1> [<INPUT2> ...]
```

Supported formats:
- **TIFF (`.tif` / `.tiff`)**: 2D real-valued phase array; if 3D with `<= 4` channels (last or first axis `<= 4`), band `0` is used. Non-finite values (`NaN`/`Inf`) are treated as invalid pixels.
- **NPZ (`.npz`)**: Must contain:
  - `noisy_wrapped_phase`: 2D real-valued phase array in radians.
  - `valid_mask` (optional): Boolean mask with the same shape as the phase array; defaults to `np.isfinite` if omitted.

### 2. Coregistered Complex SLC Master/Slave Pair (`--slc MASTER SLAVE`)

Pass a pair of coregistered complex SAR images (`MASTER` and `SLAVE` must share the same shape). The interferometric wrapped phase is computed automatically as `angle(master * conj(slave))` in `[-π, π)`:

```bash
python Predict.py --slc <MASTER> <SLAVE>
```

Supported formats (any combination for `MASTER` and `SLAVE`):
- **Complex TIFF (`.tif` / `.tiff`)**: 2D complex array (e.g., `complex64`).
- **Two-Band I/Q TIFF (`.tif` / `.tiff`)**: 3D real-valued array of shape `(H, W, 2)` or `(2, H, W)`, representing in-phase (`I`) and quadrature (`Q`) components (`I + 1j * Q`).
- **NPY (`.npy`)**: 2D complex array.
- **NPZ (`.npz`)**: Must contain:
  - `slc`: 2D complex array.
  - `valid_mask` (optional): Boolean mask matching the image shape.

> For complex SLC inputs, only pixels that are finite (`isfinite`), non-zero (`real != 0` or `imag != 0`), and valid in both `MASTER` and `SLAVE` are included.

### Quick Test (Run All 3 Test Datasets Together)

```bash
python Predict.py test_data_123/test_data1/noisy_phase.tif test_data_123/test_data2/noisy_phase.tif test_data_123/test_data3/phase_noisy_r_fluct.tif
```

---

# InSAR-NetV4（中文说明）

> **使用声明（Non-Commercial Use Only）**  
> 本代码库及预训练模型仅限学术研究与学习交流使用，**禁止用于任何商业用途**。

## 作者与引用说明（Authors & Citation）

- **作者**：Wang Yang, Yi He, Juan M. Lopez-Sanchez, Qing Zhu, Alejandro Mestre-Quereda, Lifeng Zhang, Wenhui Wang, Youdong Chen
- **论文**：*Integrating physical modeling and data-driven learning: A DCNN for InSAR phase filtering and applications*
- **期刊**：*ISPRS Journal of Photogrammetry and Remote Sensing*, 2026, 239: 605–631
- **DOI**：[10.1016/j.isprsjprs.2026.06.027](https://doi.org/10.1016/j.isprsjprs.2026.06.027)

如果您在研究或项目中使用了本代码库或相关方法，请引用上述论文：

```bibtex
@article{yang2026insarnet,
  title   = {Integrating physical modeling and data-driven learning: A DCNN for InSAR phase filtering and applications},
  author  = {Yang, Wang and He, Yi and Lopez-Sanchez, Juan M. and Zhu, Qing and Mestre-Quereda, Alejandro and Zhang, Lifeng and Wang, Wenhui and Chen, Youdong},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  volume  = {239},
  pages   = {605--631},
  year    = {2026},
  month   = {sep},
  doi     = {10.1016/j.isprsjprs.2026.06.027}
}
```

## 数据输入说明

`Predict.py` 支持以下两种数据输入方式（二者互斥，不可同时传入）：

### 1. 实数缠绕相位文件（位置参数 `INPUT`）

直接传入一个或多个噪声缠绕相位文件（单位：弧度，至少 `2×2` 像素，且不能为复数）：

```bash
python Predict.py <INPUT1> [<INPUT2> ...]
```

支持格式：
- **TIFF (`.tif` / `.tiff`)**：二维实数相位矩阵；若为三维数组且波段数 `<= 4`（最后一维或第一维 `<= 4`），默认读取第 `0` 波段。非有限值（`NaN`/`Inf`）自动视作无效像元。
- **NPZ (`.npz`)**：需包含以下键：
  - `noisy_wrapped_phase`：二维实数相位数组（弧度制）。
  - `valid_mask`（可选）：与相位同形状的布尔有效像元掩膜；未提供时以 `np.isfinite` 自动生成。

### 2. 配准复数 SLC 主从影像对（`--slc MASTER SLAVE`）

传入一对已配准的复数 SAR 主从影像（`MASTER` 与 `SLAVE` 尺寸须一致），程序自动计算干涉缠绕相位 `angle(master * conj(slave))`（范围 `[-π, π)`）：

```bash
python Predict.py --slc <MASTER> <SLAVE>
```

支持格式（`MASTER` 与 `SLAVE` 可使用以下任意受支持格式）：
- **复数 TIFF (`.tif` / `.tiff`)**：二维复数矩阵（如 `complex64`）。
- **双波段 I/Q TIFF (`.tif` / `.tiff`)**：三维实数数组，形状为 `(H, W, 2)` 或 `(2, H, W)`，两波段依次对应实部 `I` 与虚部 `Q`（组合为 `I + 1j * Q`）。
- **NPY (`.npy`)**：二维复数数组。
- **NPZ (`.npz`)**：需包含以下键：
  - `slc`：二维复数数组。
  - `valid_mask`（可选）：与影像同形状的布尔有效像元掩膜。

> 复数 SLC 输入中，仅同时满足有限值（`isfinite`）、非零（`real != 0` 或 `imag != 0`）且主从影像均有效的像元会被参与计算。

### 快速测试（同时测试 3 组测试数据）

```bash
python Predict.py test_data_123/test_data1/noisy_phase.tif test_data_123/test_data2/noisy_phase.tif test_data_123/test_data3/phase_noisy_r_fluct.tif
```
