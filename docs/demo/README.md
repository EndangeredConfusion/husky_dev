# 在笔记本演示 Husky · Gazebo 86 Field

适用于 Windows x86-64 笔记本、WSL 2、Ubuntu 24.04、WSLg 和支持 CUDA BF16 的 NVIDIA GPU。桌面机验证环境为 ROS 2 Jazzy、Gazebo Harmonic、Nav2、Clearpath 和独立 Conda 环境 `husky-gazebo-policy`。现场窗口用 Gazebo 俯视相机显示整座场地。

## 第一次准备

先在笔记本 PowerShell 运行 `wsl -l -v`。如果还没有 Ubuntu 24.04，在管理员 PowerShell 运行 `wsl --install -d Ubuntu-24.04`，按提示重启、创建 Linux 用户，然后运行 `wsl --update`。以下示例使用该发行版的默认用户。[WSL 命令说明](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)

在笔记本 Ubuntu Bash 中获取当前演示代码：

```bash
git clone https://github.com/EndangeredConfusion/husky_dev.git ~/husky_dev
```

如果已经克隆了仓库，在工作区运行 `git pull --ff-only`。完成后直接进入下方环境安装步骤。

也可以使用离线源码包。将本次交付的 `husky-demo-source.tar.gz` 复制到笔记本 Windows 的 **Downloads**。压缩包包含演示脚本、ROS 源码和模型权重。首次使用时，在 PowerShell 中解压到新的 Linux 工作区：

```powershell
$bundle = wsl -d Ubuntu-24.04 -- wslpath -u "$env:USERPROFILE\Downloads\husky-demo-source.tar.gz"
wsl -d Ubuntu-24.04 --cd '~' -- mkdir husky_dev
if ($LASTEXITCODE -eq 0) { wsl -d Ubuntu-24.04 --cd '~/husky_dev' -- tar -xzf $bundle }
wsl -d Ubuntu-24.04 --cd '~' -- bash
```

在打开的 **Ubuntu Bash** 中按顺序完成[安装 ROS、构建工作区和创建专用 Conda 环境](../transformer/README.md#laptop-gazebo-environment)。已经准备好的桌面机可以直接从下一节开始。

## 会前试跑与现场命令

在 **Ubuntu Bash** 中运行。演示脚本自动加载 ROS 和工作区，并调用专用环境里的 GPU Python。

```bash
cd ~/husky_dev
./demo.sh --start 13 1 --lambda 2 7 2 2 --decisions 1   # 会前检查：短路线，预期选右上 G1
./demo.sh --start 15 4 --lambda 7 2 2 2 --decisions 5   # 两分钟录像使用的全场转角配置
./demo.sh --start 3 9 --lambda 2 2 7 2 --decisions 3    # 掉头录像配置
./demo.sh --lambda 2 2 7 2                              # 随机起点，跑完整 episode
./demo.sh --list-cells                                  # 列出可选起点
```

每次只运行一行。先等窗口显示场地、当前位置和第一条决策，再看 Husky 移动。**黄色圈**表示当前目标，**白圈**是 Husky，轨迹随车更新。按 **Q** 或 **Esc** 结束本场，终端返回后即可换参数。从 PowerShell 直接启动同一短路线也可以：

```powershell
wsl -d Ubuntu-24.04 -- bash -lc 'cd ~/husky_dev && ./demo.sh --start 13 1 --lambda 2 7 2 2 --decisions 1'
```

| 参数 | 含义 |
|---|---|
| `--start X Y` | 起始格；省略时从 67 个可通行格中随机选取，终端会打印坐标。 |
| `--lambda G0 G1 G2 G3` | 左上、右上、左下、右下，每项 0–10。默认 `7 2 2 2`。 |
| `--decisions N` | 可选的正整数上限。省略时按 episode 运行，1,500 个原语步共 300 次决策。中途到达目标后仍可继续。 |

会前短测应看到 `Decision 1`、Husky 移动，最后显示 `Finished: Decision limit reached`。整场自然结束显示 `Finished: Episode complete`。若显示 `Error`，底栏给出原因和最后确认的格子。终端打印的 `runs/live-demo-*` 目录里，`launch.log` 记录启动和导航，`display.jsonl` 记录界面事件，`decisions.csv` 记录已完成的决策。如果 CUDA 或 WSLg 检查失败，先按环境指南排查；也可以提前将两段已录好的 MP4 复制到笔记本作会议备用。
