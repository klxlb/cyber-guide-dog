// 赛博导盲犬 · 电脑端服务控制台
// 双击后自动拉起 python 服务，界面显示状态、地址、帧率，下面的框是调试日志。
// 编译：tools\build_console.ps1（用系统自带 csc，不需要装任何东西）
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows.Forms;

namespace GuideVision
{
    public class ServiceConsole : Form
    {
        private readonly string root;
        private readonly string python;
        private readonly string logFile;

        private Label stateLabel;
        private Label localLabel;
        private Label phoneLabel;
        private Label streamLabel;
        private Label fpsLabel;
        private Label framesLabel;
        private Label providerLabel;
        private TextBox logBox;
        private Button btnStart;
        private Button btnStop;
        private Button btnDebug;
        private Button btnLogs;
        private Timer pollTimer;

        private Process service;
        private bool serviceOnline;
        private int lastFrames = -1;
        private DateTime lastFrameAt = DateTime.Now;
        private bool closingForReal;
        private bool polling;
        private TextBox apiBox;
        private Label cloudLabel;
        private DateTime lastCloudQuery = DateTime.MinValue;

        private static readonly Color Bg = Color.FromArgb(16, 21, 28);
        private static readonly Color Card = Color.FromArgb(24, 31, 40);
        private static readonly Color Fg = Color.FromArgb(230, 237, 243);
        private static readonly Color Dim = Color.FromArgb(139, 152, 165);
        private static readonly Color Ok = Color.FromArgb(63, 208, 137);
        private static readonly Color Wait = Color.FromArgb(240, 186, 76);
        private static readonly Color Bad = Color.FromArgb(255, 107, 107);

        public ServiceConsole()
        {
            root = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
            python = Path.Combine(root, @"assets\.venv\Scripts\python.exe");
            if (!File.Exists(python)) python = Path.Combine(root, @".venv\Scripts\python.exe");
            // 单独一份日志：服务自己的日志由 python 写，两边编码不同混在一个文件里会变乱码
            logFile = Path.Combine(root, "logs",
                "ui-" + DateTime.Now.ToString("yyyyMMdd-HHmmss") + ".log");

            BuildUi();

            pollTimer = new Timer();
            pollTimer.Interval = 2000;
            pollTimer.Tick += delegate { Poll(); };
            pollTimer.Start();

            FormClosing += OnFormClosing;
        }

        private void BuildUi()
        {
            Text = "赛博导盲犬 · 电脑端服务";
            ClientSize = new Size(820, 736);
            MinimumSize = new Size(700, 520);
            BackColor = Bg;
            ForeColor = Fg;
            Font = new Font("Microsoft YaHei UI", 9F);
            StartPosition = FormStartPosition.CenterScreen;
            try
            {
                Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            }
            catch { }

            stateLabel = new Label();
            stateLabel.SetBounds(16, 14, 788, 40);
            stateLabel.Font = new Font("Microsoft YaHei UI", 16F, FontStyle.Bold);
            stateLabel.ForeColor = Dim;
            stateLabel.Text = "● 正在检查…";
            stateLabel.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            Controls.Add(stateLabel);

            Panel card = new Panel();
            card.SetBounds(16, 60, 788, 92);
            card.BackColor = Card;
            card.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            Controls.Add(card);

            localLabel = AddInfo(card, 12, 6);
            phoneLabel = AddInfo(card, 410, 6);
            streamLabel = AddInfo(card, 12, 34);
            providerLabel = AddInfo(card, 410, 34);
            fpsLabel = AddInfo(card, 12, 62);
            framesLabel = AddInfo(card, 410, 62);

            localLabel.Text = "本机访问　—";
            phoneLabel.Text = "手机访问　—";
            streamLabel.Text = "推流地址　—";
            providerLabel.Text = "深度加速　—";
            fpsLabel.Text = "当前帧率　—";
            framesLabel.Text = "已处理　—";

            btnStart = MakeButton("启动服务", 16, 164, 120);
            btnStart.Click += delegate { StartService(); };
            btnStop = MakeButton("停止服务", 146, 164, 120);
            btnStop.Click += delegate { StopService(true); };
            btnDebug = MakeButton("打开调试页", 276, 164, 130);
            btnDebug.Click += delegate { OpenUrl("http://127.0.0.1:8765/"); };
            btnLogs = MakeButton("打开日志目录", 416, 164, 130);
            btnLogs.Click += delegate { OpenPath(Path.Combine(root, "logs")); };

            Label tip = new Label();
            tip.SetBounds(560, 172, 244, 20);
            tip.ForeColor = Dim;
            tip.TextAlign = ContentAlignment.MiddleRight;
            tip.Text = "下方为调试窗口，实时输出";
            tip.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            Controls.Add(tip);

            // 云端 API：在这里填一次 Key 就行，不用再手改配置文件
            Label apiLabel = new Label();
            apiLabel.SetBounds(16, 210, 78, 26);
            apiLabel.Text = "云端 Key";
            apiLabel.ForeColor = Dim;
            Controls.Add(apiLabel);

            apiBox = new TextBox();
            apiBox.SetBounds(98, 206, 400, 28);
            apiBox.BackColor = Color.FromArgb(10, 14, 19);
            apiBox.ForeColor = Fg;
            apiBox.BorderStyle = BorderStyle.FixedSingle;
            apiBox.Font = new Font("Consolas", 10F);
            Controls.Add(apiBox);

            Button btnKey = MakeButton("保存 Key", 508, 204, 100);
            btnKey.Click += delegate { SaveCloudKey(); };

            Button btnCloud = MakeButton("测试云端", 618, 204, 100);
            btnCloud.Click += delegate { TestCloud(); };

            cloudLabel = new Label();
            cloudLabel.SetBounds(726, 210, 78, 26);
            cloudLabel.ForeColor = Dim;
            cloudLabel.Text = "未配置";
            Controls.Add(cloudLabel);

            logBox = new TextBox();
            logBox.SetBounds(16, 248, 788, 470);
            logBox.Multiline = true;
            logBox.ReadOnly = true;
            logBox.ScrollBars = ScrollBars.Vertical;
            logBox.WordWrap = false;
            logBox.BackColor = Color.FromArgb(10, 14, 19);
            logBox.ForeColor = Color.FromArgb(160, 220, 175);
            logBox.BorderStyle = BorderStyle.FixedSingle;
            logBox.Font = new Font("Consolas", 9F);
            logBox.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
            Controls.Add(logBox);
        }

        private Label AddInfo(Panel parent, int x, int y)
        {
            Label l = new Label();
            l.SetBounds(x, y, 386, 22);
            l.ForeColor = Fg;
            l.BackColor = Color.Transparent;
            l.Text = "";
            parent.Controls.Add(l);
            return l;
        }

        private Button MakeButton(string text, int x, int y, int w)
        {
            Button b = new Button();
            b.SetBounds(x, y, w, 34);
            b.Text = text;
            b.FlatStyle = FlatStyle.Flat;
            b.BackColor = Color.FromArgb(45, 57, 72);
            b.ForeColor = Fg;
            b.FlatAppearance.BorderColor = Color.FromArgb(70, 86, 105);
            b.Cursor = Cursors.Hand;
            Controls.Add(b);
            return b;
        }

        protected override void OnShown(EventArgs e)
        {
            base.OnShown(e);
            AppendLog("[界面] 工作目录 " + root);
            Poll();
            if (serviceOnline)
            {
                AppendLog("[界面] 检测到服务已经在运行，这里只做显示");
                return;
            }
            // 再确认一次：服务可能正忙于推理，第一次没答上来不代表没在跑
            Timer probe = new Timer();
            probe.Interval = 1200;
            probe.Tick += delegate
            {
                probe.Stop();
                probe.Dispose();
                Poll();
                if (serviceOnline) AppendLog("[界面] 检测到服务已经在运行，这里只做显示");
                else StartService();
            };
            probe.Start();
        }

        // ---------- 服务进程 ----------

        private void StartService()
        {
            if (serviceOnline || (service != null && !service.HasExited))
            {
                AppendLog("[界面] 服务已经在运行，不需要重复启动");
                return;
            }
            if (!File.Exists(python))
            {
                AppendLog("[界面] 找不到 " + python + "，请确认 exe 放在 guide-vision 目录里");
                return;
            }

            ProcessStartInfo psi = new ProcessStartInfo(python, "-m uvicorn app.main:app --host 0.0.0.0 --port 8765");
            psi.WorkingDirectory = root;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.StandardOutputEncoding = Encoding.UTF8;
            psi.StandardErrorEncoding = Encoding.UTF8;
            psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";

            service = new Process();
            service.StartInfo = psi;
            service.EnableRaisingEvents = true;
            service.OutputDataReceived += delegate(object s, DataReceivedEventArgs ev)
            {
                if (ev.Data != null) AppendLog(ev.Data);
            };
            service.ErrorDataReceived += delegate(object s, DataReceivedEventArgs ev)
            {
                if (ev.Data != null) AppendLog(ev.Data);
            };
            service.Exited += delegate
            {
                try
                {
                    BeginInvoke((Action)delegate
                    {
                        AppendLog("[界面] 服务进程已退出");
                        serviceOnline = false;
                        UpdateState();
                        UpdateButtons();
                    });
                }
                catch { }
            };

            try
            {
                service.Start();
                service.BeginOutputReadLine();
                service.BeginErrorReadLine();
                AppendLog("[界面] 已启动服务，正在加载模型（首次约 10 秒）…");
            }
            catch (Exception ex)
            {
                AppendLog("[界面] 启动失败：" + ex.Message);
            }
            UpdateButtons();
        }

        private void StopService(bool tellUser)
        {
            if (service == null || service.HasExited)
            {
                serviceOnline = false;
                UpdateState();
                UpdateButtons();
                if (tellUser) AppendLog("[界面] 服务当前没有在运行");
                return;
            }
            try
            {
                service.Kill();
                AppendLog("[界面] 已停止服务");
            }
            catch (Exception ex)
            {
                AppendLog("[界面] 停止失败：" + ex.Message);
            }
            serviceOnline = false;
            lastFrames = -1;
            UpdateState();
            UpdateButtons();
        }

        private void UpdateButtons()
        {
            bool running = service != null && !service.HasExited;
            btnStart.Enabled = !running;
            btnStop.Enabled = running;
        }

        private void OnFormClosing(object sender, FormClosingEventArgs e)
        {
            if (closingForReal) return;
            if (service == null || service.HasExited) return;

            DialogResult r = MessageBox.Show(
                "关闭窗口会一并停止电脑端服务，手机就连不上了。\n\n确定要停止并退出吗？",
                "赛博导盲犬", MessageBoxButtons.YesNo, MessageBoxIcon.Question);
            if (r != DialogResult.Yes)
            {
                e.Cancel = true;
                return;
            }
            closingForReal = true;
            StopService(false);
        }

        // ---------- 状态 ----------

        private void Poll()
        {
            // 网络请求放到后台线程：在界面线程上等 3 秒会让整个窗口卡住
            if (polling) return;
            polling = true;
            System.Threading.ThreadPool.QueueUserWorkItem(delegate
            {
                string json = HttpGet("http://127.0.0.1:8765/api/health");
                try
                {
                    BeginInvoke((Action)delegate
                    {
                        polling = false;
                        ApplyHealth(json);
                    });
                }
                catch
                {
                    polling = false;
                }
            });
        }

        private void ApplyHealth(string json)
        {
            if (json == null)
            {
                if (serviceOnline) AppendLog("[界面] 服务停止响应");
                serviceOnline = false;
                UpdateState();
                UpdateButtons();
                return;
            }

            serviceOnline = true;
            double fps = Num(json, "fps");
            int frames = (int)Num(json, "frames");
            string provider = Str(json, "provider");
            int errors = CountErrors(json);

            if (frames != lastFrames)
            {
                lastFrames = frames;
                lastFrameAt = DateTime.Now;
            }
            bool phone = (DateTime.Now - lastFrameAt).TotalSeconds < 6 && frames > 0;

            localLabel.Text = "本机访问　http://127.0.0.1:8765";
            phoneLabel.Text = "手机访问　http://" + LocalIp() + ":8765";
            streamLabel.Text = "推流地址　ws://" + LocalIp() + ":8765/ws/stream";
            providerLabel.Text = "深度加速　" + (provider == null || provider.Length == 0 ? "未加载" : provider);
            fpsLabel.Text = "当前帧率　" + fps.ToString("0.0") + " fps　|　模型错误 " + errors + " 次";
            framesLabel.Text = "已处理　" + frames + " 帧" + BlindText(json);

            UpdateState();
            UpdateButtons();

            if ((DateTime.Now - lastCloudQuery).TotalSeconds > 10)
            {
                lastCloudQuery = DateTime.Now;
                QueryCloud();
            }
        }

        private void UpdateState()
        {
            bool procAlive = service != null && !service.HasExited;
            bool phone = (DateTime.Now - lastFrameAt).TotalSeconds < 6 && lastFrames > 0;

            // 以“服务真的答不答话”为准，而不是自己有没有起进程：
            // 用户也可能先开了黑窗口，这边只负责显示。
            if (serviceOnline)
            {
                if (phone)
                {
                    stateLabel.Text = "● 运行中 · 手机已连接";
                    stateLabel.ForeColor = Ok;
                }
                else
                {
                    stateLabel.Text = "● 运行中 · 等待手机连接";
                    stateLabel.ForeColor = Wait;
                }
            }
            else if (procAlive)
            {
                stateLabel.Text = "● 正在启动，加载模型中…";
                stateLabel.ForeColor = Wait;
            }
            else
            {
                stateLabel.Text = "● 服务未启动";
                stateLabel.ForeColor = Bad;
            }
        }

        /// <summary>盲道状态：让明眼人一眼看出分割模型到底认没认出来</summary>
        private string BlindText(string json)
        {
            if (json.IndexOf("\"blind_path\"") < 0) return "";
            bool found = json.IndexOf("\"found\":true") >= 0 || json.IndexOf("\"found\": true") >= 0;
            if (!found) return " · 无盲道";
            bool crossing = json.IndexOf("\"crossing\":true") >= 0 || json.IndexOf("\"crossing\": true") >= 0;
            if (crossing) return " · 斑马线";
            double off = Num(json, "offset");
            if (off < -0.10) return " · 盲道在左";
            if (off > 0.10) return " · 盲道在右";
            return " · 盲道居中";
        }

        // ---------- 云端 API Key ----------

        private void QueryCloud()
        {
            System.Threading.ThreadPool.QueueUserWorkItem(delegate
            {
                string json = HttpGet("http://127.0.0.1:8765/api/cloud_config");
                if (json == null) return;
                bool has = json.IndexOf("\"has_key\":true") >= 0 || json.IndexOf("\"has_key\": true") >= 0;
                string tail = Str(json, "key_tail");
                string model = Str(json, "model");
                try
                {
                    BeginInvoke((Action)delegate
                    {
                        cloudLabel.Text = has ? "已配置" : "未配置";
                        cloudLabel.ForeColor = has ? Ok : Dim;
                        if (has) AppendLogOnce("[云端] 已配置 Key（尾号 " + tail + "），模型 " + model);
                    });
                }
                catch { }
            });
        }

        private string lastCloudLog = "";

        private void AppendLogOnce(string line)
        {
            if (line == lastCloudLog) return;
            lastCloudLog = line;
            AppendLog(line);
        }

        private void SaveCloudKey()
        {
            string key = apiBox.Text.Trim();
            if (key.Length == 0)
            {
                AppendLog("[云端] 请先粘贴 Key 再保存");
                return;
            }
            AppendLog("[云端] 正在保存 Key…");
            System.Threading.ThreadPool.QueueUserWorkItem(delegate
            {
                string resp = HttpPost("http://127.0.0.1:8765/api/cloud_config",
                    "{\"api_key\":\"" + key.Replace("\"", "") + "\"}");
                try
                {
                    BeginInvoke((Action)delegate
                    {
                        if (resp == null) AppendLog("[云端] 保存失败：服务没在跑");
                        else
                        {
                            AppendLog("[云端] Key 已保存，手机上双击屏幕就能问云端了");
                            apiBox.Text = "";
                            lastCloudQuery = DateTime.MinValue;
                            QueryCloud();
                        }
                    });
                }
                catch { }
            });
        }

        private void TestCloud()
        {
            AppendLog("[云端] 正在问云端“这是什么”（要有手机画面才有意义）…");
            System.Threading.ThreadPool.QueueUserWorkItem(delegate
            {
                string resp = HttpPost("http://127.0.0.1:8765/api/ask", "{\"question\":\"这是什么\"}");
                string text = resp == null ? "服务没在跑" : Str(resp, "speech");
                try { BeginInvoke((Action)delegate { AppendLog("[云端] 回答：" + text); }); }
                catch { }
            });
        }

        private string HttpPost(string url, string json)
        {
            try
            {
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create(url);
                req.Method = "POST";
                req.ContentType = "application/json";
                // 云端识别 + 语音合成可能十几秒，超时放宽
                req.Timeout = 60000;
                req.ReadWriteTimeout = 60000;
                req.Proxy = null;
                byte[] data = Encoding.UTF8.GetBytes(json);
                req.ContentLength = data.Length;
                using (Stream s = req.GetRequestStream()) s.Write(data, 0, data.Length);
                using (WebResponse resp = req.GetResponse())
                using (StreamReader sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                {
                    return sr.ReadToEnd();
                }
            }
            catch
            {
                return null;
            }
        }

        private string HttpGet(string url)
        {
            try
            {
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create(url);
                // 模型正在推理时服务会慢一点，超时给足，否则会误判成“没启动”再起一个
                req.Timeout = 3000;
                req.ReadWriteTimeout = 3000;
                req.Proxy = null;
                using (WebResponse resp = req.GetResponse())
                using (StreamReader sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                {
                    return sr.ReadToEnd();
                }
            }
            catch
            {
                return null;
            }
        }

        private static double Num(string json, string key)
        {
            Match m = Regex.Match(json, "\"" + key + "\"\\s*:\\s*([0-9.]+)");
            double v;
            if (m.Success && double.TryParse(m.Groups[1].Value,
                    System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out v))
                return v;
            return 0;
        }

        private static string Str(string json, string key)
        {
            Match m = Regex.Match(json, "\"" + key + "\"\\s*:\\s*\"?([^,\"}]*)");
            return m.Success ? m.Groups[1].Value.Trim() : "";
        }

        private static int CountErrors(string json)
        {
            Match m = Regex.Match(json, "\"errors\"\\s*:\\s*\\[(.*?)\\]");
            if (!m.Success) return 0;
            string body = m.Groups[1].Value.Trim();
            if (body.Length == 0) return 0;
            return body.Split(',').Length;
        }

        private string LocalIp()
        {
            try
            {
                foreach (IPAddress ip in Dns.GetHostEntry(Dns.GetHostName()).AddressList)
                {
                    if (ip.AddressFamily == AddressFamily.InterNetwork && !IPAddress.IsLoopback(ip))
                        return ip.ToString();
                }
            }
            catch { }
            return "127.0.0.1";
        }

        // ---------- 日志 ----------

        private void AppendLog(string line)
        {
            if (logBox.InvokeRequired)
            {
                try { BeginInvoke((Action)delegate { AppendLog(line); }); }
                catch { }
                return;
            }

            // 自己发的健康检查请求不用显示，否则两秒一条会把识别日志冲掉
            if (line.IndexOf("/api/health") >= 0) return;

            logBox.AppendText(DateTime.Now.ToString("HH:mm:ss") + "  " + line + "\r\n");

            // 只保留最近 600 行，跑一天也不会因为文本太长变卡
            if (logBox.Lines.Length > 700)
            {
                string[] lines = logBox.Lines;
                logBox.Text = string.Join("\r\n", lines, lines.Length - 600, 600);
                logBox.SelectionStart = logBox.TextLength;
                logBox.ScrollToCaret();
            }

            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(logFile));
                // 新建时写 BOM，记事本打开中文才不会乱码
                if (!File.Exists(logFile)) File.WriteAllText(logFile, "", new UTF8Encoding(true));
                File.AppendAllText(logFile, DateTime.Now.ToString("HH:mm:ss") + "  " + line + "\r\n", new UTF8Encoding(false));
            }
            catch { }
        }

        private void OpenUrl(string url)
        {
            // 服务没起来就打开浏览器，只会看到一个"拒绝连接"的白页，
            // 用户看不出是服务没启动还是坏了。先探一下，直接说清楚。
            if (url.IndexOf("127.0.0.1") >= 0 || url.IndexOf("localhost") >= 0)
            {
                if (HttpGet("http://127.0.0.1:8765/api/health") == null)
                {
                    AppendLog("[界面] 调试页打不开：服务还没起来");
                    MessageBox.Show(
                        "服务还没启动，所以调试页打不开。\r\n\r\n" +
                        "请先点左边的「启动服务」，等状态变成绿色（模型加载约 5～10 秒），再点这个按钮。",
                        "服务未启动", MessageBoxButtons.OK, MessageBoxIcon.Information);
                    return;
                }
            }
            try { Process.Start(url); }
            catch (Exception ex) { AppendLog("[界面] 打不开浏览器：" + ex.Message); }
        }

        private void OpenPath(string path)
        {
            try
            {
                Directory.CreateDirectory(path);
                Process.Start("explorer.exe", "\"" + path + "\"");
            }
            catch (Exception ex)
            {
                AppendLog("[界面] 打不开目录：" + ex.Message);
            }
        }

        [STAThread]
        public static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new ServiceConsole());
        }
    }
}
