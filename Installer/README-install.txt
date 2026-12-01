具身智能实验室 · Windows 安装说明
====================================

一、安装包内容
  EAI-Lab-Setup-v1.0/
  ├─ install.bat         ← 双击运行安装
  ├─ install.ps1         ← 安装脚本（由 install.bat 调用）
  ├─ payload.zip         ← 运行文件（约 340 MB，解压后约 1.0 GB）
  └─ README-install.txt  ← 本文件

二、安装前提
  - Windows 10 / Windows 11（64 位）
  - 至少 3 GB 可用磁盘空间
  - 无需管理员权限（默认装到当前用户 LOCALAPPDATA）
  - 安装包自带 Godot 4.7.2 运行时与 Python 3.12.13 环境，
    不需要另装 Python / Godot / MuJoCo / PyTorch。

三、安装步骤
  1. 把整个 EAI-Lab-Setup-v1.0 文件夹解压到本地磁盘（不要在压缩包里直接运行）。
  2. 双击「install.bat」。
  3. 按回车使用默认目录（%LOCALAPPDATA%\Programs\EAI-Lab），
     或粘贴其他目录（例如 D:\EAI-Lab）后回车。
  4. 等待解压完成（1–3 分钟，取决于磁盘速度）。
  5. 安装程序会创建桌面与开始菜单快捷方式「具身智能实验室」，
     可选择立即启动。

四、启动与关闭
  双击桌面「具身智能实验室」快捷方式（或安装目录\EAI-Lab\start-lab.bat）：
    1) 后台启动 MuJoCo + FastAPI 后端（127.0.0.1:8765）；
    2) 等待健康检查就绪（最多 90 秒）；
    3) 打开 Godot 3D 实验室客户端；
    4) 关闭客户端时自动结束后端。
  后端日志：安装目录\Data\logs\backend.log

五、卸载
  运行安装目录\EAI-Lab\uninstall.bat。
  注意：Data 目录（SQLite 实验记录、示教、模型、回放）会一并删除，
  需要保留请先备份。

六、常见问题
  Q1. install.bat 一闪而过：
      把安装包放到本地磁盘（非网络盘/只读目录）；确认磁盘空间；
      也可右键「以管理员身份运行」。
  Q2. 启动提示「后端 90 秒内未就绪」：
      查看 Data\logs\backend.log 与 backend.err.log；常见原因是 8765
      端口被占用，关闭占用程序或重启后重试。
  Q3. 首次运行 Windows 提示「已保护你的电脑 / SmartScreen」：
      程序未做数字签名，点「更多信息」→「仍要运行」即可；
      本程序完全本地运行，不上传数据。
  Q4. 3D 视图黑屏 / Vulkan 错误：
      更新显卡驱动；或用兼容模式启动：
      tools\godot\Godot_v4.7.2-stable_win64.exe --path GodotClient --rendering-method gl_compatibility

七、目录说明
  EAI-Lab\
  ├─ start-lab.bat / launch.ps1   启动脚本
  ├─ uninstall.bat / uninstall.ps1 卸载脚本
  ├─ GodotClient\      3D 客户端工程（Forward+）
  ├─ PythonBackend\    MuJoCo / 运动学 / 视觉 / BC / RL / FastAPI 后端
  ├─ PythonRuntime\    自带 Python 3.12 运行时
  ├─ tools\godot\      Godot 4.7.2 运行时
  ├─ Docs\             架构 / API / 用户手册 / 验证记录
  └─ Data\             运行期数据

八、已知限制（如实说明）
  - 安装包是「脚本安装器 + 压缩负载」，不是带签名的 MSI/EXE：
    本机无法下载 Godot 导出模板（1222 MB，实测约 15 KB/s），
    也没有代码签名证书，因此没有做成导出的独立 exe。
  - 客户端是 Godot 4.7.2（原设计要求 Unity，本机无 Unity 与许可证）。
  - 移动安装目录后需重新运行 install.bat 修正 Python 路径。
