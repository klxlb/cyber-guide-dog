"""把 App 的界面和内置语音提取出来，做成一个可以离线打开、点着玩的 HTML 演示页。

为什么要做这个：作品要提交到社区，模板要求给一个「可公开访问的体验地址」。
这是个安卓 App，没有 Web 版，所以按模板允许的方式做一个 HTML 交互原型：
界面比例、交互、播报用的都是真的（音频直接取自 APK 里的 tts 资源）。

用法：
    python tools/make_demo.py
输出：
    D:\\test1\\体验版-赛博导盲犬.html
"""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TTS = ROOT / "android" / "app" / "src" / "main" / "assets" / "tts"
_data = json.loads((ROOT / "tools" / "tts_tokens.json").read_text(encoding="utf-8"))
# gen_tts.ps1 是先把 tokens 全部合成，再把 ui 追加在后面，所以索引是两段拼起来
TOKENS = list(_data["tokens"]) + list(_data.get("ui", []))
OUT = ROOT.parent / "体验版-赛博导盲犬.html"

# 演示里会用到的词，顺序不重要，脚本自己按词表查索引
WANTED = [
    "已开始", "已暂停",
    "沿盲道直行", "盲道在左边，向左靠", "盲道向右转", "盲道断了", "前方斑马线",
    "前方暂时没有障碍", "正前方", "左前方", "右前方", "两米", "三米", "一米", "不到一米",
    "有", "行人", "长椅", "自行车", "汽车", "台阶或路沿", "地上有盲道", "盲道在右边，向右靠",
]


def load_audio() -> dict:
    index = {t: i for i, t in enumerate(TOKENS)}
    out = {}
    for token in WANTED:
        i = index.get(token)
        if i is None:
            print("词表里没有:", token)
            continue
        f = TTS / ("t%03d.wav" % i)
        if not f.exists():
            print("缺音频:", f.name)
            continue
        out[token] = base64.b64encode(f.read_bytes()).decode("ascii")
    return out


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>赛博导盲犬 4.2 · 交互演示</title>
<style>
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body {
    margin: 0; min-height: 100vh; background: #0b0f14; color: #e6edf3;
    font-family: -apple-system, "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
    display: flex; align-items: center; justify-content: center; gap: 48px;
    padding: 32px 24px; flex-wrap: wrap;
  }
  .phone {
    position: relative; width: 360px; height: 740px; border-radius: 44px;
    background: #05080c; border: 8px solid #1b232d; flex: 0 0 auto;
    box-shadow: 0 24px 80px rgba(0,0,0,.6), inset 0 0 0 1px #2a3441;
    overflow: hidden;
  }
  .notch {
    position: absolute; top: 10px; left: 50%; transform: translateX(-50%);
    width: 110px; height: 22px; background: #05080c; border-radius: 0 0 16px 16px; z-index: 30;
  }
  .screen { position: absolute; inset: 0; overflow: hidden; }
  svg.scene { position: absolute; inset: 0; width: 100%; height: 100%; }

  .status {
    position: absolute; top: 44px; left: 16px; right: 16px; z-index: 20;
    font-size: 11.5px; line-height: 1.7; color: #cfdae6;
    background: rgba(8,12,17,.62); border: 1px solid rgba(120,150,180,.18);
    border-radius: 10px; padding: 8px 10px; backdrop-filter: blur(6px);
    font-variant-numeric: tabular-nums;
  }
  .status b { color: #3fd089; font-weight: 600; }
  .status .warn { color: #ffb454; }

  .bubble {
    position: absolute; left: 16px; right: 16px; bottom: 132px; z-index: 20;
    background: rgba(10,15,21,.86); border: 1px solid rgba(63,208,137,.35);
    border-radius: 14px; padding: 12px 14px; font-size: 17px; line-height: 1.5;
    min-height: 52px; opacitY: 0; transition: opacity .18s;
    backdrop-filter: blur(8px);
  }
  .bubble.on { opacity: 1; }
  .bubble small { display: block; margin-top: 6px; font-size: 11px; color: #7d8b9a; }

  .hintbar {
    position: absolute; left: 16px; right: 16px; bottom: 96px; z-index: 20;
    font-size: 11px; color: #8b98a5; text-align: center; line-height: 1.5;
  }

  .fab {
    position: absolute; right: 20px; bottom: 22px; z-index: 25;
    width: 88px; height: 88px; border-radius: 50%; border: none; cursor: pointer;
    font-size: 17px; font-weight: 600; color: #04120b;
    background: radial-gradient(circle at 35% 30%, #63f0a8, #23a86a);
    box-shadow: 0 10px 30px rgba(35,168,106,.45), inset 0 -3px 10px rgba(0,0,0,.25);
    transition: transform .12s;
  }
  .fab:active { transform: scale(.94); }
  .fab.stop {
    background: radial-gradient(circle at 35% 30%, #ff8f8f, #d04545);
    color: #260606; box-shadow: 0 10px 30px rgba(208,69,69,.42);
  }

  .notes { width: 460px; max-width: 100%; flex: 0 1 auto; }
  .notes h1 { font-size: 22px; margin: 0 0 4px; letter-spacing: .5px; }
  .notes .sub { color: #7d8b9a; font-size: 13px; margin-bottom: 22px; }
  .card {
    background: #121821; border: 1px solid #1d2632; border-radius: 12px;
    padding: 14px 16px; margin-bottom: 12px;
  }
  .card h2 { font-size: 13px; margin: 0 0 10px; color: #63f0a8; font-weight: 600; letter-spacing: .4px; }
  .card p { margin: 0 0 8px; font-size: 13px; line-height: 1.75; color: #b8c4d0; }
  .card p:last-child { margin-bottom: 0; }
  .k { color: #e6edf3; }
  .yes { color: #3fd089; }
  .no { color: #ff7b7b; }
  ul { margin: 0; padding-left: 18px; }
  li { font-size: 13px; line-height: 1.9; color: #b8c4d0; }
  .tag {
    display: inline-block; font-size: 11px; padding: 2px 8px; border-radius: 999px;
    background: rgba(99,240,168,.12); color: #63f0a8; margin-right: 6px;
  }
  .steps { display: flex; gap: 8px; margin-top: 4px; }
  .step {
    flex: 1; text-align: center; font-size: 11px; color: #8b98a5;
    background: #0f141b; border: 1px solid #1d2632; border-radius: 8px; padding: 9px 4px;
  }
  .step.on { border-color: #23a86a; color: #63f0a8; background: rgba(35,168,106,.1); }
  @media (max-width: 880px) { body { gap: 28px; } .phone { transform: scale(.92); } }
</style>
</head>
<body>

<div class="phone">
  <div class="notch"></div>
  <div class="screen">
    <svg class="scene" id="scene" viewBox="0 0 360 740" preserveAspectRatio="none"></svg>

    <div class="status" id="status">
      赛博导盲犬 4.2 · <span id="st">未开始</span><br>
      帧率 <b id="fps">--</b> · 耗时 <b id="ms">--</b> ms · 俯角 <b id="pitch">--</b>°
    </div>

    <div class="bubble" id="bubble"></div>
    <div class="hintbar" id="hint">点右下角圆钮开始 · 连点两下屏幕问「前面是什么」</div>

    <button class="fab" id="fab">开始</button>
  </div>
</div>

<div class="notes">
  <h1>赛博导盲犬 4.2</h1>
  <div class="sub">手机上跑的实时视觉助手 · 交互演示（真实界面比例 + 真实播报音频）</div>

  <div class="card">
    <h2>这个演示是什么</h2>
    <p>原件是安卓 App。这里按产品形态还原成手机界面，播报用的是 <span class="k">APK 内置的原始 WAV 片段</span>，
    拼接顺序和真机一致——所以听到的节奏就是盲人实际听到的。</p>
    <p>点<span class="k">右下角圆钮</span>开始，它会依次走过 5 个场景：盲道直行、左侧行人、盲道偏左、盲道断了 + 斑马线、一路通畅。</p>
  </div>

  <div class="card">
    <h2>三条设计上的死规矩</h2>
    <ul>
      <li><span class="k">只有一个按钮</span>：88dp 圆钮固定在右下角，摸一次就记住位置</li>
      <li><span class="k">不用系统语音</span>：国内手机常没有 Google TTS，所以 100 段音频内置在 APK 里拼接</li>
      <li><span class="k">不说「小心」</span>：只报事实，「正前方一米有行人」，停还是绕由人判断</li>
    </ul>
  </div>

  <div class="card">
    <h2>播报规则</h2>
    <p><span class="yes">会说</span>　6 米内可能撞上的障碍 · 5 米内的行人 · 6 米内且不在侧面的车（只报最近那辆）· 脚下盲道方向</p>
    <p><span class="no">不会说</span>　3 米外侧面物体 · 一路通畅（只在刚转通时说一次）· 人堆里的每一个人 · 红绿灯颜色</p>
    <p style="margin-top:10px"><span class="tag">无震动</span><span class="tag">提示音 250ms</span><span class="tag">同句 12 秒内不重复</span><span class="tag">语速 1.4×</span></p>
  </div>

  <div class="card">
    <h2>技术要点</h2>
    <p>手机端 <span class="k">Kotlin + ONNX Runtime</span>；检测 yolo26n，盲道是 137 MB 老师模型蒸馏出的
    <span class="k">11 MB</span> 小模型，每 3 帧跑一次。</p>
    <p>距离不是猜框大小，而是「框底行像素 + 陀螺仪俯角」反推：<br>
    <span class="k">d = H / tan( atan2(y−cy, fy) + pitch )</span><br>
    少了俯角这一项，低头看路面时会高估一倍。</p>
  </div>

  <div class="card">
    <h2>这是辅助工具</h2>
    <p>不能替代盲杖、导盲犬或他人搀扶。悬空的树枝、半开的窗、晾衣绳目前看不到。</p>
  </div>
</div>

<script>
const AUDIO = __AUDIO__;

/* ---------- 场景数据：每一幕的播报词与画面元素 ---------- */
const SCENES = [
  {
    name: "盲道居中",
    tokens: ["沿盲道直行"],
    blind: { center: 0, turn: 0, broken: false },
    boxes: [],
    fps: "9.8", ms: "78", pitch: "12"
  },
  {
    name: "左前方两米有行人",
    tokens: ["左前方", "两米", "有", "行人"],
    blind: { center: 0, turn: 0, broken: false },
    boxes: [{ x: 0.18, y: 0.46, w: 0.20, h: 0.30, label: "行人 2.0m", risk: "mid" }],
    fps: "9.6", ms: "81", pitch: "11"
  },
  {
    name: "盲道偏左",
    tokens: ["盲道在左边，向左靠"],
    blind: { center: -0.16, turn: 0, broken: false },
    boxes: [],
    fps: "9.9", ms: "76", pitch: "14"
  },
  {
    name: "盲道断了，前方斑马线",
    tokens: ["盲道断了", "前方斑马线"],
    blind: { center: 0, turn: 0, broken: true },
    boxes: [{ x: 0.06, y: 0.30, w: 0.88, h: 0.16, label: "斑马线", risk: "low" }],
    fps: "9.7", ms: "80", pitch: "13"
  },
  {
    name: "一路通畅",
    tokens: ["前方暂时没有障碍"],
    blind: { center: 0, turn: 0, broken: false },
    boxes: [],
    fps: "9.9", ms: "75", pitch: "12"
  }
];

const HORIZON = 300;      // 地平线 y
const BOTTOM = 740;       // 画面底

/* 把归一化坐标换成屏幕坐标（近大远小的简易透视） */
function quad(y0, y1, halfW) {
  const w0 = halfW * (0.12 + 1.9 * (y0 - HORIZON) / (BOTTOM - HORIZON));
  return { x0: 180 - w0, x1: 180 + w0, w0 };
}

function drawScene(scene) {
  const svg = document.getElementById("scene");
  const b = scene.blind;
  const shift = b.center * 120;

  // 地面 / 天空
  let s = `
    <defs>
      <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#2b3a4a"/><stop offset="1" stop-color="#0e141b"/>
      </linearGradient>
      <linearGradient id="road" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#2a3038"/><stop offset="1" stop-color="#4a5158"/>
      </linearGradient>
      <linearGradient id="tile" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#d9a63a"/><stop offset="1" stop-color="#f2c65a"/>
      </linearGradient>
    </defs>
    <rect width="360" height="740" fill="url(#sky)"/>
    <rect y="${HORIZON}" width="360" height="${BOTTOM - HORIZON}" fill="url(#road)"/>
  `;

  // 斑马线
  if (scene.boxes.some(x => x.label === "斑马线")) {
    for (let i = 0; i < 7; i++) {
      const y = 250 + i * 12;
      s += `<rect x="${20 + i * 2}" y="${y}" width="${320 - i * 4}" height="5" fill="#cfd6dd" opacity=".55"/>`;
    }
  }

  // 盲道条带（分段画，近处宽远处窄）
  if (!b.broken) {
    const steps = 14;
    for (let i = 0; i < steps; i++) {
      const y0 = HORIZON + (BOTTOM - HORIZON) * (i / steps) * 0.98 + 30;
      const y1 = HORIZON + (BOTTOM - HORIZON) * ((i + 1) / steps) * 0.98 + 30;
      const a = quad(y0, y1, 26), c = quad(y1, y1 + 1, 26);
      const dx0 = shift * (i / steps), dx1 = shift * ((i + 1) / steps);
      s += `<polygon points="${a.x0 + dx0},${y0} ${a.x1 + dx0},${y0} ${c.x1 + dx1},${y1} ${c.x0 + dx1},${y1}"
              fill="url(#tile)" opacity="${0.55 + 0.4 * (i / steps)}"/>`;
      s += `<polygon points="${a.x0 + dx0 + 3},${y0} ${a.x1 + dx0 - 3},${y0} ${c.x1 + dx1 - 3},${y1} ${c.x0 + dx1 + 3},${y1}"
              fill="none" stroke="#8a6414" stroke-width=".8" opacity=".5"/>`;
    }
  } else {
    // 盲道断掉：只画近处一小截
    for (let i = 0; i < 4; i++) {
      const y0 = HORIZON + (BOTTOM - HORIZON) * (i / 14) * 0.98 + 30;
      const y1 = HORIZON + (BOTTOM - HORIZON) * ((i + 1) / 14) * 0.98 + 30;
      const a = quad(y0, y1, 26), c = quad(y1, y1 + 1, 26);
      s += `<polygon points="${a.x0},${y0} ${a.x1},${y0} ${c.x1},${y1} ${c.x0},${y1}" fill="url(#tile)" opacity=".8"/>`;
    }
  }

  // 检测框
  for (const bx of scene.boxes) {
    if (bx.label === "斑马线") continue;
    const x = bx.x * 360, y = bx.y * 740, w = bx.w * 360, h = bx.h * 740;
    const color = bx.risk === "mid" ? "#ffb454" : "#ff7b7b";
    s += `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none"
            stroke="${color}" stroke-width="2" rx="4" stroke-dasharray="6 4"/>
          <rect x="${x}" y="${y - 17}" width="${bx.label.length * 8 + 12}" height="17" fill="${color}" rx="3"/>
          <text x="${x + 6}" y="${y - 4}" font-size="11" fill="#101418"
            font-family="system-ui" font-weight="600">${bx.label}</text>`;
  }
  svg.innerHTML = s;
}

/* ---------- 语音播放：按真机的顺序，一段一段拼 ---------- */
let audioCtx = null;
function beep(freq, dur) {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const o = audioCtx.createOscillator(), g = audioCtx.createGain();
  o.frequency.value = freq; o.type = "sine";
  g.gain.setValueAtTime(0.0001, audioCtx.currentTime);
  g.gain.exponentialRampToValueAtTime(0.25, audioCtx.currentTime + 0.01);
  g.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + dur / 1000);
  o.connect(g); g.connect(audioCtx.destination);
  o.start(); o.stop(audioCtx.currentTime + dur / 1000 + 0.02);
}

function playTokens(tokens, onPlayer) {
  const nodes = tokens.filter(t => AUDIO[t]);
  if (!nodes.length) return Promise.resolve();
  return new Promise(resolve => {
    let i = 0;
    const next = () => {
      if (i >= nodes.length) { resolve(); return; }
      const a = new Audio("data:audio/wav;base64," + AUDIO[nodes[i]]);
      a.onended = next;
      a.onerror = next;
      if (onPlayer) a.volume = 1;
      a.play().catch(next);
      i++;
    };
    next();
  });
}

/* ---------- 主流程 ---------- */
let running = false, idx = 0, timer = null, step = 0;
const fab = document.getElementById("fab");
const bubble = document.getElementById("bubble");
const hint = document.getElementById("hint");
const st = document.getElementById("st");

function setBubble(tokens) {
  bubble.classList.add("on");
  bubble.innerHTML = tokens.join("") + '<small>↑ 这是真机内置音频拼接出来的效果</small>';
}

async function runScene(i) {
  const scene = SCENES[i];
  drawScene(scene);
  document.getElementById("fps").textContent = scene.fps;
  document.getElementById("ms").textContent = scene.ms;
  document.getElementById("pitch").textContent = scene.pitch;
  hint.textContent = "场景 " + (i + 1) + "/" + SCENES.length + " · " + scene.name;

  const urgent = scene.boxes.some(b => b.risk === "mid");
  beep(urgent ? 880 : 660, urgent ? 240 : 120);

  // 多句的场景分两拍说，和真机一致（盲道断了 → 前方斑马线）
  if (scene.tokens.length > 1 && scene.name.includes("斑马线")) {
    setBubble([scene.tokens[0]]);
    await playTokens([scene.tokens[0]]);
    await new Promise(r => setTimeout(r, 700));
    setBubble(scene.tokens);
    await playTokens(scene.tokens.slice(1));
  } else {
    setBubble(scene.tokens);
    await playTokens(scene.tokens);
  }
}

function tick() {
  if (!running) return;
  runScene(idx % SCENES.length);
  idx++;
  timer = setTimeout(tick, 5200);
}

fab.addEventListener("click", () => {
  running = !running;
  if (running) {
    fab.textContent = "停止";
    fab.classList.add("stop");
    st.textContent = "识别中";
    beep(660, 120);
    playTokens(["已开始"]);
    idx = 0;
    tick();
  } else {
    fab.textContent = "开始";
    fab.classList.remove("stop");
    st.textContent = "已暂停";
    clearTimeout(timer);
    playTokens(["已暂停"]);
    bubble.classList.remove("on");
    hint.textContent = "点右下角圆钮开始 · 连点两下屏幕问「前面是什么」";
    drawScene(SCENES[0]);
  }
});

// 连点两下屏幕 = 「这是什么」（真机上也是双击，不加按钮）
let lastTap = 0;
document.querySelector(".screen").addEventListener("click", e => {
  if (e.target === fab) return;
  const now = Date.now();
  if (now - lastTap < 600) { lastTap = 0; onDoubleTap(); } else { lastTap = now; }
});

function onDoubleTap() {
  if (!running) { hint.textContent = "先点右下角圆钮开始"; return; }
  const texts = ["正前方三米有长椅", "左前方两米有行人", "右前方有自行车"];
  const t = texts[Math.floor(Math.random() * texts.length)];
  bubble.classList.add("on");
  bubble.innerHTML = t + '<small>↑ 连点两下屏幕问「前面是什么」的返回</small>';
  hint.textContent = "云端 / 本地细看：识别画面中间那块是什么";
}

drawScene(SCENES[0]);
</script>
</body>
</html>
"""


def main() -> int:
    audio = load_audio()
    total = sum(len(v) for v in audio.values()) / 1024
    html = HTML.replace("__AUDIO__", json.dumps(audio, ensure_ascii=False))
    OUT.write_text(html, encoding="utf-8")
    print("词条 %d 个，音频 %.0f KB（base64）" % (len(audio), total))
    print("已生成", OUT, "%.0f KB" % (OUT.stat().st_size / 1024))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
