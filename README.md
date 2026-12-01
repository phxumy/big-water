# 周期性饮水与补水的原水残留

[中文研究报告](report/Research_Report.md) · [各模型的数值核查](report/Validation.md) · [四种情景的首次达标时间](results/figures/scenario_comparison.png) · [校准情景的饮水与补水动画](results/animations/calibrated_drink_refill.gif)

默认工况从 2 L 全旧水开始，每小时喝一次，保留 100 mL 后补满，每轮 10 h。**排出 99.9999%** 对应剩余旧水 0.002 mL。经过一次本机 COMSOL 补水浓度场校准的直立取水模型约需 42 h。完全混合为 48 h，三维分层、靠扩散交换的五瓣瓶对照约为 239 h。实瓶倾斜下的精确寿命尚无实测标定。

## 打开模型和结果

| 入口 | 内容 |
|---|---|
| [轴对称饮水 MPH](models/2D/axis_drink_base.mph) | 2 L 起始，中央端口抽水，液面下移，含瞬态速度与示踪 |
| [轴对称补水 MPH](models/2D/axis_refill_base.mph) | 100 mL 全旧水起始，加至 2 L，含移动网格、瞬态 k–ε 与稀物质传递 |
| [平底](models/3D/flat_diffusion.mph)、[中心凹底](models/3D/dome_diffusion.mph)、[五瓣底](models/3D/petal_diffusion.mph) | 校准液位下的三维分层分子扩散，各有一小时解 |
| [最后半口饮水](models/2D/axis_drink_handoff.mph)、[继承其末场的补水](models/2D/axis_refill_handoff.mph) | 相同 495 个节点交接速度和浓度，验证首轮半口与补水的阶段衔接 |
| [三维完整小晃动 MPH](models/3D/wave3d_joint.mph) | 100 mL、1° 等效重力激励 0.5 s，再自由释放 1 s |
| [三维水气短时晃动 MPH](models/3D/slosh_early3.mph) | 平底 100 mL 余水池，峰值 3° 的等效重力摆动，观察开始后 0–0.06 s 的水平集 |
| [校准情景的逐轮残留](results/processed_data/transport_fit_cycles.csv) | 从初始到第 100 轮的全域积分 |
| [原始节点和体网格](results/raw_data) | COMSOL 导出的坐标、速度、浓度、单元连接，周期输运的场快照和模态 |
| [图像](results/figures) 与 [动画](results/animations) | 图表为 PNG 和 PDF，动画色标固定，红色代表旧水、蓝色代表新水 |

在 COMSOL 5.4 或支持读取该格式的版本打开 MPH，选“结果”查看已存的解。完整内腔 STL 在 [models/3D](models/3D) 中，坐标单位为 mm，导入 COMSOL 的液体四面体坐标为 m。二维与三维分别使用各自的近似底形，不能直接叠合其节点。

## 在本机复现

在本文件所在目录打开 PowerShell。现成环境是 `D:\anaconda3\python.exe`，包括 NumPy、SciPy、pandas、Matplotlib、Pillow 和 threadpoolctl。系统 PATH 的 Python 3.9 缺少绘图库。本机 COMSOL 安装在 `D:\COMSOL Multiphysics 5.4`，使用 Java API、comsolcompile 和 comsolbatch。许可证探测和系统版本见[日志](logs/environment.json)。MATLAB R2021a 与 LiveLink 存在，本次求解走 Java。

```powershell
$py = 'D:\anaconda3\python.exe'
$env:COMSOL_ROOT = 'D:\COMSOL Multiphysics 5.4'
& $py scripts/run_simulation/environment.py
& $py models/analytical/ideal.py
& $py tests/ideal_tests.py
```

设置文件 [parameters.yaml](config/parameters.yaml) 使用 JSON 兼容的 YAML，字段名含单位。编辑时保留双引号、花括号和数组格式。单次时序自动处理最后一小口。二维 ALE、三维嵌套网格与水平集短窗各有适用几何条件，子报告说明了液面与槽顶的位置限制。批处理通常会覆盖同名算例的上次输出；保留不同研究结果时，使用不同标签或项目副本。

**轴对称 CFD 与验算**

```powershell
& $py scripts/build_comsol_model/AxisRun.py drink
& $py scripts/build_comsol_model/AxisRun.py refill
& $py scripts/build_comsol_model/AxisAudit.py
& $py scripts/build_comsol_model/AxisConservativeCheck.py --dt .05
& $py scripts/build_comsol_model/AxisConservativeCheck.py --dt .025
& $py scripts/visualization/axis_fields.py
```

脚本在独立临时目录编译 Java。COMSOL 5.4 在本机读写作业输入输出需要专用的批处理首选项目录。命令仅为该作业设置文件访问与自动恢复选项。各网格、时间步和守恒形式的标签及复算命令见[二维方法](report/Axisymmetric.md)。

**周期输运、拟合和参数扫描**

```powershell
& $py scripts/run_simulation/transport_run.py
& $py scripts/eigenmode_analysis/transport_arnoldi.py
& $py tests/transport_validation.py
& $py scripts/parameter_sweep/transport_sweep.py
& $py scripts/visualization/transport_cfd_compare.py
& $py scripts/parameter_sweep/transport_fit.py
& $py scripts/run_simulation/transport_run.py --calibrated
```

默认给定回流情景、拟合独立情景分别写入 `transport_*` 和 `transport_fit_*`。拟合需要原生补水与粗网格、收紧时间步的全程数据，这些已随项目交付。文件记录训练时刻、留出时刻、候选范围和跨网格复核。默认与校准两组数值场独立保存。[周期输运数值方法](report/Transport.md)

**三维几何、扩散和分层周期**

```powershell
& $py scripts/build_geometry/bottle_geometry.py --refine-petal
& ./scripts/build_comsol_model/Bottle3Run.ps1
& ./scripts/build_comsol_model/Bottle3Run.ps1 -Geometry petal_refined
& $py scripts/build_geometry/stratified_cycles.py
& $py scripts/build_geometry/stratified_cycles.py --rings 8 --spacing-mm 1 --steps 8 --tag refined
& $py scripts/build_geometry/flat_column_check.py
& $py scripts/build_geometry/sloshing.py
& $py scripts/build_comsol_model/Wave3DRun.py
& $py tests/geo3_tests.py
& $py scripts/build_geometry/geo3_figures.py
```

3D 周期程序与 COMSOL 满瓶扩散模型使用相同的参数化几何设计，各自从体积反求液位。独立 Python 三维 FEM 直接推进 100 轮，COMSOL 扩散 MPH 保存固定满液域的一小时工况。三种瓶型的静态倾斜、线性波动和联合加密另见[三维方法与复现细节](report/Geometry3D.md)。

**三维非线性自由面短窗**

```powershell
& $py scripts/run_simulation/slosh.py --angle 0 --tag early0
& $py scripts/run_simulation/slosh.py --angle 3 --tag early3
& $py scripts/run_simulation/slosh.py --angle 12 --tag early12
& $py scripts/run_simulation/slosh.py --angle 3 --dt .0025 --tag early_dt
& $py scripts/visualization/slosh_results.py
```

0、3、12° 对应静置、轻、强三种等效重力激励，周期和档位在配置中可改。使用局部模型时见[界面误差记录](report/Slosh.md)。输入描述重力方向随时间变化，没有实测瓶身六自由度运动。

**图表、动画和交付检查**

```powershell
& $py scripts/visualization/residence_figures.py
& $py scripts/visualization/sensitivity.py
& $py scripts/visualization/scenarios.py
& $py tests/verify_delivery.py
```

两份饮水 GIF 分别使用默认与 CFD 校准有限体积情景的计算帧，几何与液量随阶段变化，画面时间经过压缩，物理时刻显示在图中。单次 CFD 的真实网格与速度图、各情景的长期衰减图另行导出。报告的内部链接均相对项目根目录下的文件，复制整份项目后可继续使用。
