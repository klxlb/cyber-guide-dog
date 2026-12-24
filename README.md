# 赛博导盲犬 · Guide Vision

一个跑在手机上的实时视觉感知助手。走路时它替你看着前面，用最短的话告诉你：
**有没有障碍、多远、在哪边；脚下有没有盲道、该往哪靠。**

为盲人和低视力用户设计，也给任何需要"边走边看路"的人用。

> ⚠️ 这是**辅助工具**，不是医疗器械，也不是安全设备。不能替代盲杖、导盲犬或他人搀扶。
> 悬空的树枝、半开的窗、晾衣绳这类障碍目前看不到。

---

## 下载

| 文件 | 用途 | 大小 |
|---|---|---|
| **[cyber-guide-dog-4.2.apk](https://github.com/klxlb/cyber-guide-dog/releases/latest/download/cyber-guide-dog-4.2.apk)** | 手机安装包（Android 8.0+ / arm64） | 44 MB |
| **[cyber-guide-dog-service.exe](https://github.com/klxlb/cyber-guide-dog/releases/latest/download/cyber-guide-dog-service.exe)** | 电脑端服务（可选，Windows） | 170 KB |

都在 [Releases](https://github.com/klxlb/cyber-guide-dog/releases) 页。源码用右上角 `Code → Download ZIP`，或 `git clone`。

装法：手机允许「未知来源」→ 安装 APK → 允许相机和麦克风 → 说「启动」或点右下角圆钮。

---

## 它是怎么说话的

播报刻意做得**很少**。早期版本什么都念，真实反馈是"一直响，太吵，不敢走"。现在的规则：

**会说**
- 6 米内可能撞上的障碍
- 5 米内的行人
- 6 米内、且不在侧面的车辆（多辆车只报最近那辆）
- 脚下盲道：「沿盲道直行」「盲道在左边，向左靠」「盲道向右转」「前方斑马线」

**不会说**
- 3 米外、在侧面的低风险物体
- 一路通畅时的"没有障碍"（只在刚由堵转通时说一次）
- 「小心」「注意」这类词——只报事实，「正前方一米有行人」，停还是绕由人自己判断
- 红绿灯的颜色（手机上认不准，认错比不认更危险）

**没有震动**，只有提示音 + 语音。

---

## 三条设计上的死规矩

1. **不新增任何按钮**。屏幕右下角只有一个 88dp 圆钮，摸一次就记住位置；其余全靠语音和双击屏幕。
2. **不依赖系统语音引擎**。国内很多手机没有 Google TTS，播报音频直接内置在 APK 里做拼接。
3. **不承诺安全**。它告诉你前面有什么，不替你做决定。

---

## 快速开始

### 一、只用手机（最简单）

下载 `赛博导盲犬-4.2.apk`（44 MB，Android 8.0+ / arm64；在 Releases 页或项目目录里），安装后：

1. 允许相机和麦克风权限
2. 说「启动」，或点右下角圆钮
3. 走路，听播报

**默认全程离线**，不联网、不上传画面。

### 二、连电脑用（更准）

**首次准备（只做一次）**——仓库里不含 `.venv`，需要自己装：

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` 末尾写了 torch 的显卡版 / CPU 版怎么选（有 NVIDIA 显卡训练会快几十倍）。
装完可以自检：`.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"`

**启动**：双击 `赛博导盲犬-服务.exe` → 窗口里会显示「手机访问 http://192.168.x.x:8765」
→ 手机长按圆钮勾选「用电脑识别」并填入该地址。

> Windows 首次启动可能弹防火墙提示，选「允许访问专用网络」，否则手机连不上。
> 也可以直接跑 `启动感知服务.bat`（带控制台，方便看日志）。

电脑端能多跑：单目深度估计、137 MB 盲道分割、开放词汇识别（"这是什么"）。
RTX 4060 Laptop 上单帧约 80 ms，纯 CPU 也能跑。

### 三、训练自己的盲道模型

不需要手工标注。项目里带了一个 137 MB 的"老师模型"，它会给你的走路视频自动打标签，
再教出一个 11 MB 的"学生"装进手机。

```bat
.venv\Scripts\python.exe tools\train_blindpath.py extract --video 你的视频.mp4
.venv\Scripts\python.exe tools\train_blindpath.py label
.venv\Scripts\python.exe tools\train_blindpath.py train --epochs 80
powershell -ExecutionPolicy Bypass -File tools\build_apk.ps1
```

详细步骤见 **[docs/第一次训练教程.md](docs/第一次训练教程.md)**（写给没训过模型的人）。
参数速查和踩坑记录见 **[docs/训练指南.md](docs/训练指南.md)**。

---

## 技术栈

| 层 | 用了什么 |
|---|---|
| 手机端 | Kotlin，CameraX + ONNX Runtime（arm64），前台服务保活，熄屏继续工作 |
| 电脑端 | Python 3.13 + FastAPI + uvicorn，YOLO 检测 / Depth Anything V2（DirectML）/ YOLO-Seg 盲道分割 |
| 模型 | 检测 `yolo26n`、盲道 `yolo11n-seg` 蒸馏出的 11 MB ONNX、深度 `depth_anything_v2_small` |
| 播报 | APK 内置 100 段 WAV 拼接，不依赖系统 TTS；语速已提速约 1.4 倍并裁掉首尾空白 |
| 训练 | Ultralytics，CUDA 加速，老师模型自动标注 + 几何过滤 + 正负样本分层划分 |

**距离怎么算**：不是用框的大小猜，而是用「框底行的像素 + 手机陀螺仪测到的俯角」反推地面距离：

```
d = H / tan( atan2(y - cy, fy) + pitch )
```

H 是相机高度，pitch 是光轴俯角（由 IMU 实时提供）。少了俯角这一项，低头看路面时会高估一倍。

**为什么手机端跑小模型**：137 MB 的分割模型在手机上单帧要 2～4 秒，根本没法用。
所以先在电脑上用它当老师自动标注，再蒸馏出 11 MB 的学生模型，手机端每 3 帧跑一次。

---

## 目录

```
guide-vision-pro/
├─ 赛博导盲犬-4.2.apk      手机安装包
├─ 赛博导盲犬-服务.exe      电脑端服务（可选）
├─ app/                    电脑端源码（FastAPI）
│   └─ perception/         检测、测距、深度、盲道、播报
├─ android/                手机端源码（Kotlin）
├─ tools/                  训练、打包、语音生成脚本
├─ models/                 模型权重
├─ docs/                   训练教程与踩坑记录
├─ 使用说明.md              面向使用者的完整说明
├─ NOTICE                  第三方组件与版权声明
└─ LICENSE                 本项目许可证（MIT）
```

电脑端接口与设备无关，接眼镜、机器狗只需要写新客户端：

```
POST /api/frame        一次一张 JPEG，返回结构化感知结果
WS   /ws/stream        持续推帧，逐帧返回
GET  /api/health       模型与运行状态
```

---

## 已知局限

- 只在夜间的两段路上采集过数据，**白天逆光、雨天、积水、盲道被占都没验证**
- 悬空障碍看不到（现在只用地面距离）
- 距离超过 8 米误差太大，所以只在 8 米内报具体米数
- 手机端同时跑检测 + 分割，中端机可能掉到 5～8 fps
- 手机上的盲道模型指标（mask mAP50-95 = 0.862）来自与训练集同源的验证帧，**别当通用能力看**

---

## 参与

欢迎这些方向：

- **补数据**：白天的、雨天的、老城区的、盲道被共享单车占满的
- **改播报策略**：不同城市人行道差异很大，阈值应该能按场景调
- **悬空障碍**：这是目前最大的空白
- **换设备**：眼镜、机器狗

提 issue 时请带上：场景描述（白天/夜里、人多不多、有没有盲道）、手机型号、服务端 `/api/last_result` 的输出。

---

## 许可证

- 本项目自有代码：**MIT**，见 [LICENSE](LICENSE)
- 第三方组件与权重版权声明：见 [NOTICE](NOTICE)

其中 **Ultralytics YOLO 系为 AGPL-3.0**，具有传染性——分发含其权重的软件需要一并开源，不能做成闭源商业产品。
本项目整体开源，符合该要求。

---

## 致谢

盲道分割的**老师模型**（`yolo-seg.pt`）来自 [AI-FanGe/OpenAIglasses_for_Navigation](https://github.com/AI-FanGe/OpenAIglasses_for_Navigation)（MIT）。
这份权重是整个"老师带学生"方案能成立的前提。

---

做给盲人用的东西，**「少说一句」比「多说一句」难得多**。
把功能堆上去不难，难的是判断什么时候该闭嘴。
