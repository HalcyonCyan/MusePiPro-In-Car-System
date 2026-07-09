import json
import urllib.request

url = "http://127.0.0.1:9090/v1/chat/completions"

system_prompt = (
    "你是车机语音助手。"
    "只说明你实际支持的能力：切换驻车、行车、倒车模式，查询 GPS、IMU、车速、环境、红外测温、超声波测距，处理导航，普通对话。"
    "不要声称能查天气、发短信、控制音乐、找餐厅。"
    "工具请求只输出 JSON；普通对话直接自然语言短答。"
)

messages = [{"role": "system", "content": system_prompt}]

while True:
    text = input("你：").strip()
    if text.lower() in ("exit", "quit", "q"):
        break
    if not text:
        continue

    messages.append({"role": "user", "content": text})

    body = json.dumps({
        "model": "local",
        "messages": messages,
        "max_tokens": 64,
        "temperature": 0.1,
        "stream": False,
    }, ensure_ascii=False).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    reply = data["choices"][0]["message"]["content"].strip()
    print("助手：" + reply)
    messages.append({"role": "assistant", "content": reply})
