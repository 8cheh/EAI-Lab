// 具身智能实验室 · Windows 安装程序 (setup.exe)
// 由 Scripts\build_setup_exe.ps1 用 .NET Framework csc 编译。
// 行为与 Installer\install.ps1 完全一致，但提供原生向导界面与真实解压进度。
// 负载来源：优先使用同名目录下的 payload.zip；若 exe 内嵌了 EAI.Payload 资源，
// 则把资源流式写到临时文件再解压（自包含单文件安装包）。
using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows.Forms;

namespace EAIInstaller
{
    internal sealed class SetupForm : Form
    {
        private TextBox _dirBox;
        private Button _browseBtn;
        private Button _installBtn;
        private Button _closeBtn;
        private ProgressBar _progress;
        private Label _status;
        private CheckBox _launchChk;
        private string _payloadPath;
        private bool _payloadIsTemp;
        private bool _busy;

        private const string DefaultDirName = "EAI-Lab";

        [STAThread]
        private static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new SetupForm());
        }

        private SetupForm()
        {
            Text = "具身智能实验室 · 安装程序 v1.1";
            Size = new Size(600, 340);
            MinimumSize = Size;
            StartPosition = FormStartPosition.CenterScreen;
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;

            Font = new Font("Microsoft YaHei UI", 9f);
            var root = new Panel { Dock = DockStyle.Fill, Padding = new Padding(20, 16, 20, 16) };
            Controls.Add(root);

            var title = new Label
            {
                Text = "具身智能实验室  ·  Embodied AI Laboratory",
                Font = new Font("Microsoft YaHei UI", 15f, FontStyle.Bold),
                ForeColor = Color.FromArgb(30, 90, 140),
                AutoSize = true,
                Location = new Point(20, 16)
            };
            root.Controls.Add(title);

            var sub = new Label
            {
                Text = "本机 MuJoCo + PyTorch 具身智能教学仿真平台 · Windows 64 位",
                AutoSize = true,
                ForeColor = Color.FromArgb(90, 96, 104),
                Location = new Point(21, 48)
            };
            root.Controls.Add(sub);

            var dirLabel = new Label
            {
                Text = "安装目录：",
                AutoSize = true,
                Location = new Point(22, 92)
            };
            root.Controls.Add(dirLabel);

            string defaultDir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "Programs", DefaultDirName);
            _dirBox = new TextBox
            {
                Text = defaultDir,
                Location = new Point(100, 88),
                Size = new Size(350, 26)
            };
            root.Controls.Add(_dirBox);

            _browseBtn = new Button
            {
                Text = "浏览…",
                Location = new Point(460, 88),
                Size = new Size(80, 26)
            };
            _browseBtn.Click += Browse_Click;
            root.Controls.Add(_browseBtn);

            _status = new Label
            {
                Text = "准备就绪。点击「安装」开始。",
                AutoSize = true,
                ForeColor = Color.FromArgb(60, 64, 70),
                Location = new Point(22, 140),
                Size = new Size(530, 20)
            };
            root.Controls.Add(_status);

            _progress = new ProgressBar
            {
                Location = new Point(22, 170),
                Size = new Size(518, 22),
                Minimum = 0,
                Maximum = 100,
                Value = 0
            };
            root.Controls.Add(_progress);

            _launchChk = new CheckBox
            {
                Text = "安装完成后启动实验室",
                Checked = true,
                AutoSize = true,
                Location = new Point(22, 208)
            };
            root.Controls.Add(_launchChk);

            _installBtn = new Button
            {
                Text = "安 装",
                Location = new Point(370, 252),
                Size = new Size(90, 32),
                BackColor = Color.FromArgb(31, 104, 163),
                ForeColor = Color.White,
                FlatStyle = FlatStyle.Flat
            };
            _installBtn.FlatAppearance.BorderSize = 0;
            _installBtn.Click += Install_Click;
            root.Controls.Add(_installBtn);

            _closeBtn = new Button
            {
                Text = "退出",
                Location = new Point(472, 252),
                Size = new Size(70, 32)
            };
            _closeBtn.Click += (s, e) => Close();
            root.Controls.Add(_closeBtn);

            var note = new Label
            {
                Text = "无需管理员权限 · 不创建快捷方式 · 从安装目录的 start-lab.bat 启动 · 卸载运行 uninstall.bat",
                AutoSize = true,
                ForeColor = Color.FromArgb(120, 124, 130),
                Location = new Point(22, 300)
            };
            root.Controls.Add(note);

            PreparePayload();
        }

        private void PreparePayload()
        {
            // 1) exe 同目录的 payload.zip
            string exeDir = AppDomain.CurrentDomain.BaseDirectory;
            string adjacent = Path.Combine(exeDir, "payload.zip");
            if (File.Exists(adjacent))
            {
                _payloadPath = adjacent;
                _status.Text = "安装负载：payload.zip（同目录）";
                return;
            }
            // 2) 内嵌资源
            try
            {
                Assembly asm = Assembly.GetExecutingAssembly();
                string[] names = asm.GetManifestResourceNames();
                string resName = null;
                foreach (string n in names)
                    if (n.EndsWith("EAI.Payload", StringComparison.OrdinalIgnoreCase)) { resName = n; break; }
                if (resName == null)
                {
                    _status.Text = "缺少安装负载：请把 payload.zip 放到 setup.exe 同目录。";
                    _installBtn.Enabled = false;
                    return;
                }
                string tmp = Path.Combine(Path.GetTempPath(),
                    "eai_payload_" + Guid.NewGuid().ToString("N") + ".zip");
                using (Stream input = asm.GetManifestResourceStream(resName))
                using (FileStream output = new FileStream(tmp, FileMode.Create, FileAccess.Write))
                {
                    input.CopyTo(output);
                }
                _payloadPath = tmp;
                _payloadIsTemp = true;
                _status.Text = "安装负载：内嵌资源（自包含安装包）";
            }
            catch (Exception ex)
            {
                _status.Text = "读取安装负载失败：" + ex.Message;
                _installBtn.Enabled = false;
            }
        }

        private void Browse_Click(object sender, EventArgs e)
        {
            using (var dlg = new FolderBrowserDialog())
            {
                dlg.Description = "选择安装目录";
                dlg.ShowNewFolderButton = true;
                if (!string.IsNullOrWhiteSpace(_dirBox.Text))
                    dlg.SelectedPath = _dirBox.Text;
                if (dlg.ShowDialog(this) == DialogResult.OK)
                    _dirBox.Text = dlg.SelectedPath;
            }
        }

        private void Install_Click(object sender, EventArgs e)
        {
            if (_busy || _payloadPath == null) return;
            string install = _dirBox.Text.Trim().Trim('"');
            if (string.IsNullOrWhiteSpace(install))
            {
                MessageBox.Show(this, "请先选择安装目录。", "具身智能实验室",
                    MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            _busy = true;
            _installBtn.Enabled = false;
            _browseBtn.Enabled = false;
            _progress.Value = 0;

            var worker = new BackgroundWorker { WorkerReportsProgress = true };
            worker.DoWork += (s, args) => args.Result = DoInstall(install, worker);
            worker.ProgressChanged += (s, args) =>
            {
                if (args.ProgressPercentage >= 0 && args.ProgressPercentage <= 100)
                    _progress.Value = args.ProgressPercentage;
                _status.Text = args.UserState as string ?? _status.Text;
            };
            worker.RunWorkerCompleted += (s, args) =>
            {
                _busy = false;
                if (_payloadIsTemp)
                {
                    try { File.Delete(_payloadPath); } catch { }
                }
                if (args.Error != null)
                {
                    _status.Text = "安装失败：" + args.Error.Message;
                    MessageBox.Show(this, "安装失败：\n" + args.Error.Message, "具身智能实验室",
                        MessageBoxButtons.OK, MessageBoxIcon.Error);
                    _installBtn.Enabled = true;
                    _browseBtn.Enabled = true;
                    return;
                }
                _progress.Value = 100;
                _status.Text = "安装完成：" + args.Result;
                string appRoot = args.Result as string;
                bool ok = _launchChk.Checked && MessageBox.Show(this,
                    "安装完成！\n\n安装目录：" + appRoot +
                    "\n从该目录下的 start-lab.bat 启动实验室。\n\n现在启动实验室？",
                    "安装完成", MessageBoxButtons.YesNo, MessageBoxIcon.Information) == DialogResult.Yes;
                if (ok && appRoot != null)
                {
                    try
                    {
                        Process.Start(new ProcessStartInfo(Path.Combine(appRoot, "start-lab.bat"))
                        {
                            WorkingDirectory = appRoot,
                            UseShellExecute = true
                        });
                    }
                    catch (Exception ex)
                    {
                        MessageBox.Show(this, "启动失败：" + ex.Message, "具身智能实验室",
                            MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    }
                }
            };
            worker.RunWorkerAsync();
        }

        private string DoInstall(string install, BackgroundWorker worker)
        {
            worker.ReportProgress(0, "正在创建安装目录…");
            Directory.CreateDirectory(install);

            worker.ReportProgress(2, "正在解压运行文件（约 1 GB，请勿关闭窗口）…");
            ExtractZip(_payloadPath, install, worker);

            string appRoot = Path.Combine(install, "EAI-Lab");
            if (!Directory.Exists(appRoot))
                throw new DirectoryNotFoundException("解压后未找到 EAI-Lab 目录，安装包可能损坏。");

            worker.ReportProgress(96, "正在配置 Python 环境…");
            ConfigurePython(appRoot);

            // 不创建任何快捷方式（桌面 / 开始菜单都不写）：避免无管理员权限时
            // 访问 Start Menu\Programs 被拒导致整个安装失败。用户从安装目录的 start-lab.bat 启动。
            worker.ReportProgress(100, "完成");
            return appRoot;
        }

        private void ExtractZip(string zip, string dest, BackgroundWorker worker)
        {
            string destFull = Path.GetFullPath(dest);
            if (!destFull.EndsWith(Path.DirectorySeparatorChar.ToString()))
                destFull += Path.DirectorySeparatorChar;
            using (ZipArchive za = ZipFile.OpenRead(zip))
            {
                int total = za.Entries.Count;
                int i = 0;
                foreach (ZipArchiveEntry entry in za.Entries)
                {
                    string full = Path.GetFullPath(Path.Combine(dest, entry.FullName));
                    if (!full.StartsWith(destFull, StringComparison.OrdinalIgnoreCase))
                        continue; // 防 zip-slip
                    if (entry.FullName.EndsWith("/") || entry.FullName.EndsWith("\\"))
                    {
                        Directory.CreateDirectory(full);
                    }
                    else
                    {
                        string parent = Path.GetDirectoryName(full);
                        if (!string.IsNullOrEmpty(parent)) Directory.CreateDirectory(parent);
                        entry.ExtractToFile(full, true);
                    }
                    i++;
                    if (i % 20 == 0 || i == total)
                    {
                        int pct = 2 + (int)(92.0 * i / Math.Max(1, total));
                        worker.ReportProgress(pct,
                            string.Format("正在解压运行文件… {0}/{1}", i, total));
                    }
                }
            }
        }

        private void ConfigurePython(string appRoot)
        {
            string cfg = Path.Combine(appRoot, "PythonBackend", ".venv", "pyvenv.cfg");
            if (!File.Exists(cfg)) return;
            string py = Path.Combine(appRoot, "PythonRuntime");
            string text = File.ReadAllText(cfg, Encoding.UTF8);
            text = Regex.Replace(text, @"(?m)^home\s*=.*$", "home = " + py);
            text = Regex.Replace(text, @"(?m)^executable\s*=.*$",
                "executable = " + Path.Combine(py, "python.exe"));
            // 用 UTF-8 写回：安装路径可能含中文，ASCII 会把非 ASCII 字符替换成 '?' 破坏 pyvenv.cfg。
            File.WriteAllText(cfg, text, Encoding.UTF8);
        }
    }
}
