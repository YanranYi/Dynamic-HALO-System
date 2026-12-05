# HALO v2 — 移动车辆检测 / 跟踪 / 两车碰撞预测（第一阶段：无人机悬停）

版本 `halo-v2 2026-11-09`。这一套替代之前所有零散脚本（track_cars*、track_both、measure_*、sweep_* 等），旧文件不用删，也不再用。

## 文件

| 文件 | 干什么 | 需要 |
|---|---|---|
| `halo_core.py` | 全部逻辑：投影几何、三种检测器、卡尔曼跟踪、最近接近点碰撞预测、评分 | numpy, scipy |
| `frontends.py` | 每帧流水线：检测 → (分类) → 合并 → 跟踪 → 预警 | 同上 |
| `halo_encoder.py` | 调 HALO 自己的 RADIO 编码器算 relevancy（和 sem_gridmap 同一条路径） | GPU ~4 GB |
| `halo_viz.py` | 画图：相机画面标注、俯视动图 | PIL |
| `rosio.py` | ROS 消息 ↔ numpy、RViz 标记 | — |
| `selfcheck.py` | **第一步**：检查话题、深度编码、内参、悬停、投影约定 | ROS |
| `track_live.py` | **主程序**：实时检测跟踪 + RViz 显示 + 结束时自动评分 | ROS |
| `capture.py` | 录帧、真值、HALO 累积网格（给 analyze 用） | ROS + sem_gridmap_node 在跑 |
| `analyze.py` | 重算 relevancy 网格的所有测量（扣除停放车辆） | GPU |
| `render_find.py` | find 任务的一张图: 航拍底图上叠开着的车 (绿框) 和停着的车 (青色菱形) | PIL |
| `check_static.py` | 把静态层找到的位置和人工确认的停放车画在同一张干净航拍图上 | PIL |
| `test_*.py` | 离线测试，已知答案的合成场景，`install.sh` 会全部跑一遍 | — |

## 四种检测前端（`--det`）

- `hybrid` **← 要用的方法**。只用相机：帧差找"哪里在动"，HALO relevancy 判断"是不是车"。不读深度图，不靠高度。
- `color` 只用相机：只有帧差（影子、移动的暗斑也会被当成目标，作对照）。
- `relevancy` 只用相机：只有 HALO relevancy 阈值（停放的车也会亮，作对照）。
- `depth` 用仿真的精确深度（现实中拿不到，只作上限参考）。

"只用相机"时地面距离取位姿里的飞行高度（平地假设），车顶 1.5 m 带来 1.25% 的比例误差，最多约 1 m。车带着影子时，跟踪点落在"车+影子"的中心，偏移约半个影子长；所有车偏移方向相同，所以两车之间的距离和碰撞预测不受影响（测试里验证过）。

## 运行顺序

```bash
# 0. 安装 + 离线测试（不需要 Unity）
mkdir -p /root/halo/v2
tar -xzf /root/halo/halo_v2.tar.gz -C /root/halo/v2 --strip-components=1
bash /root/halo/v2/install.sh

# 1. 起仿真（照旧 tmuxp）→ Unity Play → 取消勾选 pose cmd subscriber（无人机悬停）
source /root/ros2_ws/install/setup.bash
cd /root/halo/v2
python3 selfcheck.py                      # 必须没有 FAIL

# 2. 录数据（sem_gridmap_node 要在跑）
python3 capture.py --secs 240

# 3. 停掉 HALO 建图节点（释放显存），再分析
pkill -f sem_gridmap_node
python3 analyze.py /root/halo/v2_results/capture.npz

# 4. 实时跟踪，四种前端各 240 秒
python3 track_live.py --det hybrid --secs 240 --gif /root/halo/v2_results/hybrid.gif
python3 track_live.py --det color --secs 240
python3 track_live.py --det relevancy --secs 240
python3 track_live.py --det depth --secs 240
```

RViz：Fixed Frame = `map`；Add → By topic → `/car_tracks`（MarkerArray）和 `/car_tracks/image`（Image）。

所有结果在 `/root/halo/v2_results/`。

## 运动屏蔽建图（v2.8+，v2.11 定稿）

EMA 语义地图会把行驶的车拖成残影（实测保留 52% 信号、残影 τ≈5.7 s）。两件套修复：

- `apply_mask_patch.py`：给 HALO 的 sem_gridmap 打补丁（有 .bak，`--revert` 一键还原）。
  核心动作：圈内格子不写入——动的东西不进静态地图。实测 52%→33%，停放车 103% 零误伤。
- `mask_node.py`：纯 CPU 运动检测节点，发布 `/moving_mask` 圆圈，与建图并行跑。
  `/moving_mask_viz` 可在 RViz 里看圆柱。

两个**实验开关，实测都帮倒忙，默认关**（消融数据在论文素材里）：
- 离场雕刻（config `enable_carving: true` 打开）：车走后清零格子当帧重写。坏在车尾的
  特征光晕被满额写入——EMA 的慢本身就在过滤光晕。
- 长记忆（`mask_node.py --memory 20`）：临停目标持续屏蔽。坏在跟踪换 id 留下大量
  "墓碑圆"把路面连同残影一起冻住。车真会停红灯的场景才值得开。

用法：`python3 apply_mask_patch.py` → 重启 sem_gridmap（日志出现 `moving-object mask: ON,
carving: OFF`）→ `python3 mask_node.py --secs 400` 与建图并行。从旧版升级需先 `--revert`
再重新打补丁（脚本会自己提醒）。

## 跟踪升级（v2.12）

- **IMM 运动模型**（直行 + 左转 + 右转三个线性滤波器交互，外推用滤波后的航向变化率）：
  弯道上 2.5 s 预测误差 9.3 m → 3.5 m；"对方其实在转弯"造成的假碰撞警报砍一半以上；
  直线精度不受影响。碰撞预测自动沿弧线外推（closest_approach_tracks）。
- **防换 id**：确认过的目标丢失后滑行 ~3 s（miss_conf），仍死掉的进 4 s 复活名单
  （reid_s），再出现的匹配检测用**原 id** 接上——碰撞预测不用从零重来。
  实测合成场景断观测 4 秒 id 不变（旧版必换）。
- `track_live.py --motion cv` = 匀速预测+防换id; `--motion cv0` = 纯旧版 (消融对照)。
- v2.13：转弯率改为航向回归 + 显著性 + 死区（直行车不再被噪声"掰弯"），并加
  `warn_persist`（碰撞条件连续 3 帧成立才报警，闪烁的假冲突过不了）。实测 v2.12 线上
  精确率反而低于 CV（54% vs 64%，噪声弯桥接出假碰撞），v2.13 专治此问题。
- v2.15：持续性闸门只对"弧线对"生效（任一方在转弯才要求连续 3 帧），直线-直线对
  即时报警（与 CV 行为一致）。线上消融显示直线对不需要闸门（精确率已达上界 91%），
  闸门只该防弧线假设的抖动。

## 即时屏蔽（v2.18）

mask_node 以前只给"确认过的跟踪"画圈（要 5 帧 ≈ 1 s），每辆车进画面的头一秒都漏进静态地图。
现在背景差分出来的**每个前景团块**当帧就画圈（团块大小 + 2 m 余量），并且把最近 0.8 s
的团块圈一起发，盖住 HALO 画面比我们慢的那 0.3–0.5 s。离线测试：头一秒覆盖 56% → 100%，
停放车零误挡。消息格式不变，**HALO 补丁不用重打**。`--no-instant` 切回旧行为做对照。
RViz 里蓝圈 = 跟踪圈，橙圈 = 即时圈。

## 显存修复（v2.19）

v2.18 之前的补丁在"每个点"这一层删被屏蔽的点，要把约 1.2 GB 的点特征复制一份，显卡紧的时候会爆
（CUDA out of memory）。现在改成 HALO 按格子平均之后再删被屏蔽的格子：结果逐位相同，不再复制。
**从旧版升级必须先 `--revert` 再重新打补丁**（脚本会提醒），然后重启建图节点。

## 一条指令动静都找（v2.20）

不再按指令二选一。系统里同时有两层：**动态层**（跟踪中的运动目标）和**静态层**（停着的东西）。
"find X" 两层都查；"find a moving X" 只查动态层；"find parked X" 只查静态层；
"2 cars may collide" 这类关系类照旧只在动态层上算。

    python3 track_live.py --instruct "find a car" --secs 240 --gif /root/halo/v2_results/find.gif

静态层和跟踪共用每帧同一次编码（不额外占显存）：每格累积"像不像查询词"的分数，在动的地方
（前景团块 + 跟踪目标，外扩一格）不累积。停着的车 = 比周围高出"周围背景到典型车分数"一半以上
的小块；"典型车分数"直接取动态层跟踪到的运动目标的分类分数，所以不用写死阈值。
RViz 里青色方块 = 静态层（停着的），绿/红框 = 动态层（在动的）。GIF 里青色菱形 = 停着的。
评分：自动对照 `/root/halo/v2_results/analysis/results.json` 里人工确认的 30 辆停放车（`--parked` 可改）。

## 静态层细网格 + 边缘口径（v2.21）

- 静态层默认用 2×2 切块编码（每格 2.3 m，挤在一起的车更容易分开），每 2 s 更新一次；
  `--static-tiles 1` 退回上一版的 4.6 m 粗网格做对照。
- 画面最外 16 像素一圈：静态层不报，评分也不算（车只露一半、也没有完整的周围可比）。
- `--drop-bg "parking lot"`：**诊断开关**，让指定背景词不参与 autobg，用来验证"词竞争压低了
  停车场里车的得分"。只用于对照实验，不是正式规则。
- `check_static.py`：标题栏移到图外；边缘一圈画虚线框，里面的标注画灰圈、不计分。
