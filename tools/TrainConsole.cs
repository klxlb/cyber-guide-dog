// 赛博导盲犬 · 一键训练
// 给盲人的朋友用：每个类别一个按钮，选好视频点一下，标注→训练→打包全自动。
// 编译：tools\build_train.ps1（用系统自带 csc，不需要装 Visual Studio）
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace GuideVision
{
    public class TrainConsole : Form
    {
        private readonly string root;
        private readonly string python;

        private Label titleLabel;
        private Label stepLabel;
        private Label hintLabel;
        private RichTextBox logBox;
        private Button btnBlind;
        private Button btnRoad;
        private Button btnObjects;
        private Button btnStop;
        private Button btnOpen;
        private Button btnGo;
        private ProgressBar bar;

        private Process running;
        private volatile bool stopping;
        private bool busy;
        private bool envReady;
        /** 标注完成后卡在这里，等用户点「开始训练」再放行 */
        private ManualResetEventSlim confirmGate;

        private static readonly Color Bg = Color.FromArgb(16, 21, 28);
        private static readonly Color Card = Color.FromArgb(24, 31, 40);
        private static readonly Color Fg = Color.FromArgb(230, 237, 243);
        private static readonly Color Dim = Color.FromArgb(139, 152, 165);
        private static readonly Color Ok = Color.FromArgb(63, 208, 137);
        private static readonly Color Wait = Color.FromArgb(240, 186, 76);
        private static readonly Color Bad = Color.FromArgb(255, 107, 107);

        public TrainConsole()
        {
            root = FindRoot();
            python = Path.Combine(root, @".venv\Scripts\python.exe");
            BuildUi();
            ShowReady();
        }

        private static string FindRoot()
        {
            string dir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
            for (int i = 0; i < 3 && !string.IsNullOrEmpty(dir); i++)
            {
                if (File.Exists(Path.Combine(dir, @"tools\train_blindpath.py"))) return dir;
                DirectoryInfo up = Directory.GetParent(dir);
                if (up == null) break;
                dir = up.FullName;
            }
            return AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
        }

        // ---------- 界面 ----------

        private void BuildUi()
        {
            Text = "赛博导盲犬 · 一键训练";
            // 小屏幕或系统缩放较大时别让窗口超出屏幕，按钮宽度按实际宽度三等分
            Rectangle wa = Screen.PrimaryScreen.WorkingArea;
            int width = Math.Max(820, Math.Min(1000, wa.Width - 60));
            int height = Math.Max(620, Math.Min(760, wa.Height - 60));
            ClientSize = new Size(width, height);
            MinimumSize = new Size(830, 640);
            int innerW = width - 56;
            int gap = 16;
            int bw = (innerW - gap * 2) / 3;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Bg;
            ForeColor = Fg;
            Font = new Font("Microsoft YaHei", 11f);

            titleLabel = new Label
            {
                Text = "一键训练",
                Font = new Font("Microsoft YaHei", 26f, FontStyle.Bold),
                ForeColor = Fg,
                AutoSize = true,
                Location = new Point(28, 16),
            };

            stepLabel = new Label
            {
                Text = "准备好了",
                Font = new Font("Microsoft YaHei", 19f, FontStyle.Bold),
                ForeColor = Fg,
                AutoSize = true,
                Location = new Point(28, 74),
            };

            hintLabel = new Label
            {
                Text = "点一个类别，选中对应的视频（可以多选）。剩下的不用管。",
                Font = new Font("Microsoft YaHei", 12f),
                ForeColor = Dim,
                AutoSize = false,
                Location = new Point(30, 118),
                Size = new Size(innerW, 30),
                Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right,
            };

            btnBlind = MakeButton("训练盲道\r\n（分割 · 指路）", 28, 158, bw, Ok, "blind");
            btnRoad = MakeButton("训练井盖和车辆\r\n（路面小模型）", 28 + bw + gap, 158, bw, Ok, "road");
            btnObjects = MakeButton("训练日常物品\r\n（YOLO 80 类）", 28 + (bw + gap) * 2, 158, bw, Ok, "objects");

            btnStop = new Button
            {
                Text = "停止",
                Font = new Font("Microsoft YaHei", 12f),
                ForeColor = Fg,
                BackColor = Card,
                FlatStyle = FlatStyle.Flat,
                Location = new Point(28, 258),
                Size = new Size(140, 44),
                Enabled = false,
                Cursor = Cursors.Hand,
            };
            btnStop.FlatAppearance.BorderColor = Color.FromArgb(48, 60, 74);
            btnStop.Click += delegate { StopNow(); };

            btnOpen = new Button
            {
                Text = "打开项目文件夹",
                Font = new Font("Microsoft YaHei", 12f),
                ForeColor = Fg,
                BackColor = Card,
                FlatStyle = FlatStyle.Flat,
                Location = new Point(184, 258),
                Size = new Size(190, 44),
                Cursor = Cursors.Hand,
            };
            btnOpen.FlatAppearance.BorderColor = Color.FromArgb(48, 60, 74);
            btnOpen.Click += delegate { Process.Start("explorer.exe", root); };

            btnGo = new Button
            {
                Text = "标注没问题，开始训练",
                Font = new Font("Microsoft YaHei", 13f, FontStyle.Bold),
                ForeColor = Color.White,
                BackColor = Ok,
                FlatStyle = FlatStyle.Flat,
                Location = new Point(390, 258),
                Size = new Size(Math.Min(330, Math.Max(200, innerW - 362)), 44),
                Visible = false,
                Cursor = Cursors.Hand,
            };
            btnGo.FlatAppearance.BorderSize = 0;
            btnGo.Click += delegate
            {
                ManualResetEventSlim gate = confirmGate;
                if (gate != null) gate.Set();
            };

            bar = new ProgressBar
            {
                Location = new Point(28, 322),
                Size = new Size(innerW, 18),
                Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right,
                Style = ProgressBarStyle.Continuous,
            };

            logBox = new RichTextBox
            {
                Location = new Point(28, 352),
                Size = new Size(innerW, height - 376),
                Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right | AnchorStyles.Bottom,
                BackColor = Card,
                ForeColor = Dim,
                BorderStyle = BorderStyle.None,
                Font = new Font("Consolas", 11f),
                ReadOnly = true,
                WordWrap = false,
                ScrollBars = RichTextBoxScrollBars.Vertical,
            };

            Controls.Add(titleLabel);
            Controls.Add(stepLabel);
            Controls.Add(hintLabel);
            Controls.Add(btnBlind);
            Controls.Add(btnRoad);
            Controls.Add(btnObjects);
            Controls.Add(btnStop);
            Controls.Add(btnOpen);
            Controls.Add(btnGo);
            Controls.Add(bar);
            Controls.Add(logBox);

            FormClosing += OnClosing;
        }

        private Button MakeButton(string text, int x, int y, int w, Color color, string kind)
        {
            Button b = new Button
            {
                Text = text,
                Font = new Font("Microsoft YaHei", 15f, FontStyle.Bold),
                ForeColor = Color.White,
                BackColor = color,
                FlatStyle = FlatStyle.Flat,
                Location = new Point(x, y),
                Size = new Size(w, 84),
                Cursor = Cursors.Hand,
                Tag = kind,
            };
            b.FlatAppearance.BorderSize = 0;
            b.Click += OnTrain;
            return b;
        }

        private void ShowReady()
        {
            envReady = File.Exists(python);
            busy = false;
            btnStop.Enabled = false;
            btnOpen.Enabled = true;

            if (!envReady)
            {
                // 换一台电脑时 .venv 拷不过来（里面写死了绝对路径），就地重装
                stepLabel.Text = "还没装训练环境";
                stepLabel.ForeColor = Wait;
                hintLabel.Text = "点左边这个按钮，程序会自动装好。需要联网，第一次会比较久。";
                btnBlind.Text = "安装训练环境";
                btnBlind.BackColor = Wait;
                btnBlind.Enabled = true;
                btnRoad.Enabled = false;
                btnObjects.Enabled = false;
                Log("没找到：" + python, Wait);
                Log("点「安装训练环境」会自动创建，不用敲命令。", Fg);
                return;
            }

            stepLabel.Text = "准备好了";
            stepLabel.ForeColor = Fg;
            hintLabel.Text = "点一个类别，选中对应的视频（可以多选）。剩下的不用管。";
            btnBlind.Text = "训练盲道\r\n（分割 · 指路）";
            btnBlind.BackColor = Ok;
            btnBlind.Enabled = true;
            btnRoad.Enabled = true;
            btnObjects.Enabled = true;

            Log("项目目录：" + root);
            Log("三个按钮各训一个模型，训完会自动打包成手机安装包。");
            Log("盲道：教它认脚下的盲道和走向");
            Log("井盖和车辆：教它认井盖、汽车、自行车、摩托车、公交车、卡车");
            Log("日常物品：YOLO 能认的全部 80 类（人、椅子、杯子、门、手机等）");
            Log("提示：有 NVIDIA 显卡会快很多；没有也能训，就是慢。", Dim);
        }

        // ---------- 训练 ----------

        private void OnTrain(object sender, EventArgs e)
        {
            if (busy) return;
            if (!envReady)
            {
                InstallEnvironment();
                return;
            }
            string kind = (sender as Button).Tag as string;
            string[] videos = PickVideos(kind);
            if (videos == null || videos.Length == 0) return;
            StartCategory(kind, videos);
        }

        private string[] PickVideos(string kind)
        {
            using (OpenFileDialog dlg = new OpenFileDialog())
            {
                dlg.Title = (kind == "blind" ? "选盲道视频" : (kind == "road" ? "选有井盖或车辆的路面视频" : "选日常物品视频"))
                    + "（按住 Ctrl 可以多选）";
                dlg.Filter = "视频文件|*.mp4;*.mov;*.avi|所有文件|*.*";
                dlg.Multiselect = true;
                if (dlg.ShowDialog(this) != DialogResult.OK) return null;
                return dlg.FileNames;
            }
        }

        private void StartCategory(string kind, string[] videos)
        {
            busy = true;
            stopping = false;
            btnBlind.Enabled = false;
            btnRoad.Enabled = false;
            btnObjects.Enabled = false;
            btnStop.Enabled = true;
            btnOpen.Enabled = false;
            bar.Value = 0;
            logBox.Clear();

            Log("已选 " + videos.Length + " 段视频", Fg);
            foreach (string v in videos) Log("  " + Path.GetFileName(v));

            Thread th = new Thread(new ThreadStart(delegate { RunCategory(kind, videos); }));
            th.IsBackground = true;
            th.Start();
        }

        private void RunCategory(string kind, string[] videos)
        {
            try
            {
                string quoted = string.Join(" ", Array.ConvertAll(videos, delegate(string v) { return "\"" + v + "\""; }));
                List<string[]> steps = new List<string[]>();
                steps.Add(new string[] { "从视频里抽帧", @"tools\train_blindpath.py", "extract --video " + quoted });

                if (kind == "blind")
                {
                    steps.Add(new string[] { "标注盲道", @"tools\train_blindpath.py", "label" });
                    steps.Add(new string[] { "训练盲道模型", @"tools\train_blindpath.py", "train --epochs 80" });
                }
                else if (kind == "road")
                {
                    steps.Add(new string[] { "标注井盖和车辆", @"tools\train_road_hazards.py", "label" });
                    steps.Add(new string[] { "训练路面小模型", @"tools\train_road_hazards.py", "train --epochs 80" });
                }
                else
                {
                    steps.Add(new string[] { "标注日常物品", @"tools\train_objects.py", "label" });
                    steps.Add(new string[] { "训练日常物品模型", @"tools\train_objects.py", "train --epochs 80" });
                }

                bool pack = HasBuildTool();
                int total = steps.Count + (pack ? 1 : 0);
                int done = 0;

                foreach (string[] st in steps)
                {
                    if (stopping) return;
                    SetStep((done + 1) + "/" + total + " " + st[0], Wait);
                    SetProgress(done * 100 / total);
                    bool ok = RunProcess(python, Quote(Path.Combine(root, st[1])) + " " + st[2]);
                    if (stopping) return;
                    if (!ok)
                    {
                        Fail(st[0]);
                        return;
                    }
                    done++;
                    SetProgress(done * 100 / total);

                    // 自动标注只是机器猜的，训练前停下来让人看一眼预览，
                    // 确认没问题再往下训，避免把错误标签硬喂进去
                    if (st[0].StartsWith("标注"))
                    {
                        if (!WaitConfirm(kind)) return;
                    }
                }
                if (stopping) return;

                if (pack)
                {
                    SetStep(total + "/" + total + " 重新打包手机安装包", Wait);
                    bool ok = RunProcess("powershell.exe",
                        "-ExecutionPolicy Bypass -File " + Quote(Path.Combine(root, @"tools\build_apk.ps1")));
                    if (stopping) return;
                    if (!ok) { Fail("打包手机安装包"); return; }
                }
                else
                {
                    Log("这台电脑没装 Android 构建环境，跳过打包。模型已经更新好了。", Wait);
                    Log("把项目发给会打包的人，或装好 gv-build\\sdk 后再点一次按钮。", Dim);
                }

                SetProgress(100);
                Done(kind);
            }
            catch (Exception ex)
            {
                Fail(ex.Message);
            }
        }

        /// <summary>标注完先停下来，打开预览图让人确认；点绿色按钮才继续训练</summary>
        private bool WaitConfirm(string kind)
        {
            if (stopping) return false;
            confirmGate = new ManualResetEventSlim(false);
            string dir = PreviewDir(kind);

            Ui(delegate
            {
                btnGo.Visible = true;
                btnGo.Enabled = true;
                btnStop.Enabled = true;
                stepLabel.Text = "标注完成，等你看一眼";
                stepLabel.ForeColor = Wait;
                hintLabel.Text = dir != null
                    ? "已打开预览文件夹。框和色块贴不贴？没问题就点绿色按钮开始训练。"
                    : "这个类别没有预览图，直接点绿色按钮开始训练。";
            });

            if (dir != null)
            {
                try { Process.Start("explorer.exe", dir); } catch { }
                Log("预览目录：" + dir, Fg);
                Log("看框/色块准不准：不准就点「停止」，回去补视频或删掉错标注再重来。", Wait);
            }
            else
            {
                Log("没有预览图，直接确认即可。", Wait);
            }

            confirmGate.Wait();
            bool go = !stopping;
            Ui(delegate { btnGo.Visible = false; });
            return go;
        }

        private string PreviewDir(string kind)
        {
            string rel = kind == "blind" ? @"datasets\blindpath\preview"
                : (kind == "road" ? @"datasets\road_hazards\preview" : @"datasets\objects\preview");
            string dir = Path.Combine(root, rel);
            return Directory.Exists(dir) ? dir : null;
        }

        private bool HasBuildTool()
        {
            string home = Environment.GetEnvironmentVariable("GV_BUILD_HOME");
            if (!string.IsNullOrEmpty(home) && Directory.Exists(Path.Combine(home, "sdk"))) return true;
            DirectoryInfo parent = Directory.GetParent(root);
            return parent != null && Directory.Exists(Path.Combine(parent.FullName, @"gv-build\sdk"));
        }

        private static string Quote(string path)
        {
            return "\"" + path + "\"";
        }

        private bool RunProcess(string exe, string args)
        {
            ProcessStartInfo psi = new ProcessStartInfo(exe, args)
            {
                WorkingDirectory = root,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8,
                CreateNoWindow = true,
            };
            psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";

            Process p = new Process();
            p.StartInfo = psi;
            p.OutputDataReceived += delegate(object s, DataReceivedEventArgs e)
            {
                if (e.Data != null && Keep(e.Data)) Log(e.Data);
            };
            p.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e)
            {
                if (e.Data != null && Keep(e.Data)) Log(e.Data, Bad);
            };

            running = p;
            p.Start();
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            p.WaitForExit();
            int code = p.ExitCode;
            running = null;
            return code == 0;
        }

        /// <summary>训练进度条每帧都在刷，全写进日志会卡死界面，只留人看得懂的行</summary>
        private static bool Keep(string line)
        {
            if (line.Contains("Error") || line.Contains("Traceback") || line.Contains("ModuleNotFound")
                || line.Contains("错误") || line.Contains("失败") || line.Contains("Exception"))
                return true;
            if (line.IndexOf('\r') >= 0) return false;
            if (line.Contains("it/s")) return false;
            if (line.Contains("━")) return false;
            if (line.Contains("it]")) return false;
            return line.Trim().Length > 0;
        }

        // ---------- 装环境 ----------

        private void InstallEnvironment()
        {
            DialogResult r = MessageBox.Show(this,
                "会在项目里建一个独立的 Python 环境，并下载训练用的库（torch 等，体积很大）。\r\n\r\n需要联网，中途别关窗口。开始吗？",
                "赛博导盲犬 · 安装训练环境",
                MessageBoxButtons.OKCancel, MessageBoxIcon.Information, MessageBoxDefaultButton.Button1);
            if (r != DialogResult.OK) return;

            busy = true;
            stopping = false;
            btnBlind.Enabled = false;
            btnRoad.Enabled = false;
            btnObjects.Enabled = false;
            btnStop.Enabled = true;
            btnOpen.Enabled = false;
            bar.Value = 0;
            logBox.Clear();

            Thread th = new Thread(new ThreadStart(RunInstall));
            th.IsBackground = true;
            th.Start();
        }

        private void RunInstall()
        {
            try
            {
                SetStep("准备安装环境", Wait);
                string sys = CanRun("python", "--version") ? "python" : (CanRun("py", "--version") ? "py" : null);
                if (sys == null)
                {
                    Fail("没找到 Python");
                    Ui(delegate
                    {
                        hintLabel.Text = "请先装 Python 3.10 以上（python.org），安装时勾选 Add to PATH，再回来双击本程序。";
                    });
                    return;
                }
                Log("系统 Python：" + sys, Fg);

                SetStep("1/3 创建独立环境", Wait);
                SetProgress(10);
                if (!RunProcess(sys, "-m venv " + Quote(Path.Combine(root, ".venv")))) { Fail("创建环境"); return; }
                if (stopping) return;

                SetStep("2/3 升级 pip", Wait);
                SetProgress(20);
                if (!RunProcess(python, "-m pip install --upgrade pip")) { Fail("升级 pip"); return; }
                if (stopping) return;

                SetStep("3/3 安装训练依赖（最久，要联网）", Wait);
                SetProgress(30);
                if (!RunProcess(python, "-m pip install -r " + Quote(Path.Combine(root, "requirements.txt"))))
                {
                    Fail("安装依赖");
                    return;
                }
                if (stopping) return;

                SetProgress(100);
                Log("环境安装完成。", Ok);
                ShowReady();
            }
            catch (Exception ex)
            {
                Fail(ex.Message);
            }
        }

        private static bool CanRun(string exe, string args)
        {
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo(exe, args)
                {
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true,
                };
                using (Process p = Process.Start(psi))
                {
                    p.StandardOutput.ReadToEnd();
                    p.StandardError.ReadToEnd();
                    p.WaitForExit();
                    return p.ExitCode == 0;
                }
            }
            catch
            {
                return false;
            }
        }

        // ---------- 状态 ----------

        private void SetStep(string text, Color color)
        {
            Ui(delegate
            {
                stepLabel.Text = text;
                stepLabel.ForeColor = color;
                bool training = text.Contains("训练") || text.Contains("安装依赖");
                hintLabel.Text = training
                    ? "正在处理，这一步最久。窗口别关，可以去做别的。"
                    : "请稍等，正在自动处理。";
            });
        }

        private void SetProgress(int value)
        {
            Ui(delegate { bar.Value = Math.Max(0, Math.Min(100, value)); });
        }

        private void Log(string line)
        {
            Log(line, Dim);
        }

        private void Log(string line, Color color)
        {
            Ui(delegate
            {
                if (logBox.TextLength > 300000) logBox.Clear();
                logBox.SelectionStart = logBox.TextLength;
                logBox.SelectionLength = 0;
                logBox.SelectionColor = color;
                logBox.AppendText(line + Environment.NewLine);
                logBox.ScrollToCaret();
            });
        }

        private void RestoreButtons()
        {
            busy = false;
            bool ready = File.Exists(python);
            btnBlind.Enabled = ready;
            btnRoad.Enabled = ready;
            btnObjects.Enabled = ready;
            btnStop.Enabled = false;
            btnOpen.Enabled = true;
            btnGo.Visible = false;
            btnGo.Enabled = true;
        }

        private void Fail(string where)
        {
            busy = false;
            Ui(delegate
            {
                RestoreButtons();
                stepLabel.Text = "停在：" + where;
                stepLabel.ForeColor = Bad;
                hintLabel.Text = "上面红字是原因。改好后可以再点按钮重来。";
            });
        }

        private void Done(string kind)
        {
            string apk = NewestApk();
            string name = kind == "blind" ? "盲道" : (kind == "road" ? "井盖和车辆" : "日常物品");
            busy = false;
            Ui(delegate
            {
                RestoreButtons();
                stepLabel.Text = name + "训练完成";
                stepLabel.ForeColor = Ok;
                hintLabel.Text = apk != null
                    ? "新的安装包：" + Path.GetFileName(apk)
                    : "模型已更新，可以直接装到手机上试。";
                if (apk != null) Log("新安装包：" + apk, Ok);
                if (kind == "objects")
                {
                    Log("注意：日常物品会替换手机里的主检测器。", Wait);
                    Log("原版已备份到 models\\backup\\，效果不如原来时可以把备份改回 yolo26n.onnx。", Dim);
                }
            });
        }

        private string NewestApk()
        {
            try
            {
                FileInfo best = null;
                foreach (string f in Directory.GetFiles(root, "*.apk"))
                {
                    FileInfo fi = new FileInfo(f);
                    if (best == null || fi.LastWriteTime > best.LastWriteTime) best = fi;
                }
                return best == null ? null : best.FullName;
            }
            catch
            {
                return null;
            }
        }

        private void StopNow()
        {
            if (!busy) return;
            stopping = true;
            // 如果正卡在"等确认"，先把它放开，后台线程才退得出去
            ManualResetEventSlim gate = confirmGate;
            if (gate != null) gate.Set();
            Process p = running;
            if (p != null)
            {
                try
                {
                    Process.Start(new ProcessStartInfo("taskkill", "/T /F /PID " + p.Id)
                    {
                        CreateNoWindow = true,
                        UseShellExecute = false,
                    });
                }
                catch { }
                try { p.Kill(); } catch { }
            }
            busy = false;
            Ui(delegate
            {
                RestoreButtons();
                stepLabel.Text = "已停止";
                stepLabel.ForeColor = Wait;
                hintLabel.Text = "停在这里的数据不完整，重新训练会从头再来。";
                Log("已手动停止。", Bad);
            });
        }

        private void OnClosing(object sender, FormClosingEventArgs e)
        {
            if (!busy) return;
            DialogResult r = MessageBox.Show(this,
                "还在训练，现在关掉会中断，确定吗？", "赛博导盲犬 · 一键训练",
                MessageBoxButtons.YesNo, MessageBoxIcon.Warning, MessageBoxDefaultButton.Button2);
            if (r != DialogResult.Yes)
            {
                e.Cancel = true;
                return;
            }
            StopNow();
            Thread.Sleep(300);
        }

        /// <summary>后台线程改界面统一走这里，避免跨线程异常</summary>
        private void Ui(Action action)
        {
            if (IsDisposed) return;
            try
            {
                if (InvokeRequired) BeginInvoke(action);
                else action();
            }
            catch
            {
                // 窗口正在销毁时忽略即可
            }
        }

        [STAThread]
        public static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new TrainConsole());
        }
    }
}
