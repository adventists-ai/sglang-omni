"""Sophon-Realtime v2 on SGLive: as the voice (SOPHON_MODE=front) or as the voice and the brain (SOPHON_MODE=brain).

front  The gateway keeps its ASR, router and executor. Sophon is the voice: it hears the user, sees a screen frame every
       few seconds, and is told what the executor did (in the session's instructions) so that what it says matches what
       is done.
brain  No ASR and no router. Sophon hears the user and decides by calling tools (computer_task, stop_task,
       answer_confirmation); the gateway runs the executor and returns its outcome as the tool result.

Protocol: SGLang-Omni /v1/realtime. Calls come as response.function_call_arguments.done and are answered with a
function_call_output item; sglang.say speaks a text verbatim, a session.update of the instructions tells the model
what the executor did without it being spoken, and sglang.input_image.append shows it the screen. Point FRONT_WS at an sgl-omni server running Sophon-Realtime v2
(docs/cookbook/sophon_realtime_v2.md), or at the hosted wss://api.adventists.cn/sophon/v1/realtime?model=sophon-realtime-v2
with SOPHON_API_KEY, which takes the same events.
"""

from __future__ import annotations

import os
import re
import time

MODE = os.environ.get("SOPHON_MODE", "").strip().lower()
if MODE not in ("", "front", "brain"):
    raise ValueError(f"SOPHON_MODE must be front or brain, not {MODE!r}")
API_KEY = os.environ.get("SOPHON_API_KEY", "").strip()
VOICE = os.environ.get("SOPHON_VOICE", "").strip()
# Voices the page offers, as "name=label" items separated by commas; an empty name is the server's own default voice.
# The default list is the most used built-in voices of the hosted Sophon; a server that lacks a name uses its default.
DEFAULT_VOICES = (
    "=Default,v_jiuxiaoyue=Jiuxiaoyue,v_chinese_mandarin__gentle_senior=温柔学姐,"
    "v_chinese_mandarin__gentleman=温润男声,v_chinese_mandarin__crisp_girl=清脆少女,"
    "v_chinese_mandarin__warm_girl=温暖少女,v_chinese_mandarin__mature_woman=傲娇御姐,"
    "v_funingna_s46b=Funingna,v_chinese_mandarin__straightforward_boy=率真弟弟,"
    "v_chinese_mandarin__sincere_adult=真诚青年,v_cantonese_playfulman=活泼男声（粤语）"
)


def parse_voices(text: str, current: str = "") -> list[tuple[str, str]]:
    """(name, label) pairs from "name=label,..."; the current voice is always one of them."""
    voices: list[tuple[str, str]] = []
    for item in text.split(","):
        if not item.strip():
            continue
        name, _, label = item.partition("=")
        name = name.strip()
        if name not in (known for known, _ in voices):
            voices.append((name, label.strip() or name or "Default"))
    if current not in (name for name, _ in voices):
        voices.insert(0, (current, current or "Default"))
    return voices


VOICES = parse_voices(os.environ.get("SOPHON_VOICES", DEFAULT_VOICES), VOICE)
# A progress note at most this often while the executor acts, so Sophon can say where the task is.
NOTE_PERIOD_S = float(os.environ.get("SOPHON_NOTE_PERIOD_S", "2"))
# brain: after the user speaks during a task, the executor stays paused until Sophon decides (a tool call) or this many seconds pass.
DECIDE_S = float(os.environ.get("SOPHON_DECIDE_S", "4"))

# The voice of both modes is terse, like JARVIS: a few words to acknowledge, nothing that repeats the user or announces a plan.
STYLE = (
    "说话风格像钢铁侠的 JARVIS：沉着、简洁、礼貌。一次只说一句很短的话（一般不超过八个词），"
    "不复述用户刚说的话，不解释你打算怎么做，不说「如果……我会……」。"
    "Speak like JARVIS: calm, brief and polite; one short sentence, never repeat the user's words or describe your plan."
)
FRONT_INSTRUCTIONS = (
    "你是一个电脑操作助手的声音。另一个执行器在替用户点击和打字，你能看到屏幕。"
    "用户提出要求时，用两三个词回应（例如「好的。」「On it.」），然后安静等待。"
    "系统备注会告诉你执行器实际做了什么：只按备注如实说，不要编造屏幕上没有的内容，"
    "备注没说完成就不要说完成。执行结果由系统播报，你不要再说一遍。Reply in the user's language."
) + STYLE
BRAIN_INSTRUCTIONS = (
    "你是一个能操作电脑浏览器的语音助手，你能看到屏幕截图。"
    "用户要你在电脑上做事（点击、填写、搜索、打开页面、阅读网页内容、打字）时，调用 computer_task，"
    "把要做的事完整写进 instruction，保留用户给的名字、邮箱、选项等原话；开口只用两三个词回应（例如「好的。」「On it.」）。"
    "执行器的结果由系统播报，你不要再说一遍，也不要预告你会说什么。"
    "执行过程中用户说的话如果不是新的要求、停下或确认，就不回应，或者只回一两个词。"
    "用户中途改主意（例如「等等，改成……」），再调用一次 computer_task 写清新的要求，它会替换正在做的任务。"
    "用户让你停下、别动、算了时，调用 stop_task。"
    "执行器需要确认时会告诉你：用户同意（确认、可以、好的）就调用 answer_confirmation 并设 approve=true，"
    "用户拒绝（取消、不可以、不要）就设 approve=false。"
    "只是闲聊，或者问屏幕上现在是什么，就直接回答，不要调用工具。"
    "工具结果没说完成，就不要说已经完成；读给用户听的内容只能来自工具结果。"
    "Always reply in the language the user speaks: if the user speaks English, every sentence is in English."
) + STYLE
# Rare names the user may say; the same list SGLive gives its ASR fix-up (VOCABULARY).
_VOCAB = os.environ.get("VOCABULARY", "SGLang, vLLM").strip()
if _VOCAB:
    BRAIN_INSTRUCTIONS += (
        f"用户可能说到这些专有名词，听到相近的发音就按这个写：{_VOCAB}。"
    )
TOOLS = [
    {
        "type": "function",
        "name": "computer_task",
        "description": "Hand a task to the executor that sees the screen and uses the mouse and keyboard. "
        "Returns what was done, or the text that was asked for. A new call replaces the running task.",
        "parameters": {
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "The complete task in the user's words, with every name, value and choice they gave",
                }
            },
            "required": ["instruction"],
        },
    },
    {
        "type": "function",
        "name": "stop_task",
        "description": "Stop the running task at once.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "answer_confirmation",
        "description": "Give the user's answer to the executor's request for confirmation before a send, submit, delete or payment.",
        "parameters": {
            "type": "object",
            "properties": {"approve": {"type": "boolean"}},
            "required": ["approve"],
        },
    },
]


def headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}


# Tools after whose call Sophon says nothing more: it has already answered while making the call, and the gateway
# speaks what remains (the result of stop or confirm, the task's outcome) with sglang.say.
SILENT_TOOLS = ["computer_task", "stop_task", "answer_confirmation"]
# The newest notes on what the executor did that the model reads with its instructions
MAX_NOTES = 3


def instructions() -> str:
    return BRAIN_INSTRUCTIONS if MODE == "brain" else FRONT_INSTRUCTIONS


def session_update(voice: str = VOICE) -> dict:
    extension: dict = {}
    session: dict = {
        "type": "realtime",
        "instructions": instructions(),
        # The gateway sends the microphone as 16 kHz PCM16 and plays 24 kHz PCM16.
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": 16000}},
            "output": {"format": {"type": "audio/pcm", "rate": 24000}},
        },
        "sglang": extension,
    }
    if MODE == "brain":
        session["tools"] = TOOLS
        extension["engine"] = {"silent_tools": SILENT_TOOLS}
    if voice:
        extension["voice"] = voice
    return {"type": "session.update", "event_id": "gw-cfg", "session": session}


def image(jpeg_b64: str, t_ms: float) -> dict:
    """The screen, at t_ms on the microphone's timeline."""
    return {
        "type": "sglang.input_image.append",
        "image": jpeg_b64,
        "sglang": {"t_ms": t_ms},
    }


class Notes:
    """What the executor did, told to the model with the session's instructions (never spoken): the newest MAX_NOTES."""

    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, text: str) -> dict:
        """The session.update that gives the model the instructions with this note."""
        self.items = (self.items + [text[:600]])[-MAX_NOTES:]
        return {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": instructions() + "\n\n" + "\n".join(self.items),
            },
        }


def say(text: str) -> dict:
    return {"type": "sglang.say", "text": text[:2000]}


def call_of(event: dict) -> dict | None:
    """The call in a server event: response.function_call_arguments.done."""
    if event.get("type") == "response.function_call_arguments.done":
        return event
    return None


def tool_result(call_id: str, output: str) -> dict:
    """The answer to a call. For the SILENT_TOOLS Sophon says nothing more; what is to be said goes with sglang.say."""
    return {
        "type": "conversation.item.create",
        "item": {
            "type": "function_call_output",
            "call_id": call_id,
            "output": output[:4000],
        },
    }


def lang_of(text: str) -> str:
    """zh when the text has any CJK character, else en: the language of spoken prompts the gateway writes itself."""
    return "zh" if re.search(r"[\u3400-\u9fff]", text or "") else "en"


def describe(action: dict, done: bool = True, lang: str = "zh") -> str:
    """One short line for a note: what the executor just did (done) or is about to do."""
    kind = action.get("action", "")
    what = action.get("element") or action.get("label") or action.get("target") or ""
    if lang == "en":
        if kind in ("type", "type_text"):
            return f'{"typed" if done else "type"} "{str(action.get("text", ""))[:60]}"'
        if kind in ("click", "left_click", "double_click"):
            return (
                f'{"clicked" if done else "click"} "{what}"'
                if what
                else ("clicked on the screen" if done else "click on the screen")
            )
        if kind == "select":
            return f'{"selected" if done else "select"} "{action.get("option", "")}"'
        if kind in ("goto", "open_url"):
            return f'{"opened" if done else "open"} {action.get("url", "")}'
        if kind in ("press_key", "key", "enter"):
            return f'{"pressed" if done else "press"} {action.get("key", kind)}'
        if kind == "scroll":
            return "scrolled the page" if done else "scroll the page"
        return kind or "one step"
    verb = "了" if done else ""
    if kind in ("type", "type_text"):
        return f"输入{verb}「{str(action.get('text', ''))[:60]}」"
    if kind in ("click", "left_click", "double_click"):
        return f"点击{verb}「{what}」" if what else f"点击{verb}屏幕上的一处"
    if kind == "select":
        return f"选择{verb}「{action.get('option', '')}」"
    if kind in ("goto", "open_url"):
        return f"打开了 {action.get('url', '')}"
    if kind in ("press_key", "key", "enter"):
        return f"按了 {action.get('key', kind)}"
    if kind == "scroll":
        return "滚动了页面"
    return kind or "做了一步操作"


def confirm_prompt(action: dict, lang: str) -> str:
    """Spoken (sglang.say) when the executor stops before a send, submit, delete or payment."""
    if lang == "en":
        what = describe(action, done=False, lang="en")
        return f"{what[:1].upper()}{what[1:]} now? Please confirm or cancel."
    return f"现在{describe(action, done=False)}吗？请说确认或者取消。"


# brain: after "confirm", the tool result waits this long for the task's outcome, so Sophon can say it in one reply.
CONFIRM_WAIT_S = float(os.environ.get("SOPHON_CONFIRM_WAIT_S", "6"))
APPROVED_DONE = {
    "zh": "用户已确认，这一步已经做完。用一两句话把执行器的结果告诉用户。执行器的结果：",
    "en": "The user confirmed and the step is done. Tell the user the executor's result in one or two sentences. The executor's result: ",
}
# Tool results for answer_confirmation, in the task's language. APPROVED is used when the confirmed step is still
# running after CONFIRM_WAIT_S: it says so, because Sophon otherwise announced "Done! The form has been submitted"
# before anything was clicked; the outcome is then spoken (sglang.say) when it comes.
APPROVED = {
    "zh": "用户已确认。执行器正在做这一步，还没有完成，结果马上由系统播报。现在不要说话。",
    "en": "The user confirmed. The executor is doing this step now and has not finished; the system will announce the result in a moment. Do not say anything now.",
}
REFUSED = {
    "zh": "已取消这一步，没有执行。用一句很短的话告诉用户已经取消。",
    "en": "This step was cancelled and not carried out. Tell the user in one short sentence that it was cancelled.",
}
# Spoken verbatim (sglang.say) after the call's result.
SAY_STOPPED = {"zh": "好的，停下了。", "en": "OK, I've stopped."}
SAY_APPROVED = {
    "zh": "好的。",
    "en": "OK.",
}  # the confirmed step is still running; its outcome is announced when it comes
NO_CONFIRMATION = "现在没有需要确认的操作。"

# What is said when a task ends. all: the executor's answer, always. smart (default): the answer only when it says
# something new; an answer that mostly repeats the request or what Sophon already said becomes "Done." quiet: as smart,
# but a repeat is not announced at all. Unfinished, refused and failed tasks are always announced.
ANNOUNCE = os.environ.get("SOPHON_ANNOUNCE", "smart").strip().lower() or "smart"
if ANNOUNCE not in ("all", "smart", "quiet"):
    raise ValueError(f"SOPHON_ANNOUNCE must be all, smart or quiet, not {ANNOUNCE!r}")
# smart / quiet: the share of the answer's words that must be new (not in the request or Sophon's words) for it to be said.
REPEAT_THRESHOLD = float(os.environ.get("SOPHON_REPEAT_THRESHOLD", "0.5"))
_STOP = set(
    "a an the and or of to in on at for with by from is are was were be been has have had it its this that "
    "i i'm im you your we our my me now just all done ok okay please will would can could "
    "successfully successful".split()
)


_STOP_ZH = set(
    "的了是在把和与就也都已经吗呢吧啊呀哦嗯我你他她它们这那个一要会好请帮给过着"
)


def _terms(text: str) -> set[str]:
    """Content words (English, lightly stemmed) and character pairs (Chinese) of a text."""
    t = (text or "").lower()
    words = set()
    for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", t):
        w = w.split("'")[0]
        for suffix in ("ing", "ed", "es", "s"):
            if len(w) > 4 and w.endswith(suffix):
                w = w[: -len(suffix)]
                if suffix in ("ing", "ed") and len(w) > 3 and w[-1] == w[-2]:
                    w = w[:-1]  # submitted -> submit
                break
        if w not in _STOP:
            words.add(w)
    for run in re.findall(r"[\u3400-\u9fff]+", t):
        pairs = (run[i : i + 2] for i in range(len(run) - 1))
        words.update(p for p in pairs if not (set(p) & _STOP_ZH))
    return words


def novelty(answer: str, *context: str) -> float:
    """The share of the answer's content terms that the context (the request, Sophon's words) does not have."""
    terms = _terms(answer)
    if not terms:
        return 0.0
    known = set().union(*(_terms(c) for c in context))
    return len(terms - known) / len(terms)


def announcement(
    answer: str, finished: bool, lang: str, *context: str, mode: str | None = None
) -> str | None:
    """What to say for a task's outcome (None: nothing)."""
    mode = mode or ANNOUNCE
    if not finished or mode == "all" or novelty(answer, *context) >= REPEAT_THRESHOLD:
        return answer
    return None if mode == "quiet" else SAY_DONE[lang]


# The confirmed step ended without finishing (refused in the page, the step limit, an error): said as it is, never as done.
APPROVED_NOT_DONE = {
    "zh": "用户已确认，但这一步没有完成。用一两句话如实告诉用户。执行器的结果：",
    "en": "The user confirmed, but the step did not complete. Tell the user so in one or two sentences. The executor's result: ",
}
# Spoken by the gateway when a task ends without an answer of the executor's own, in the task's language.
SAY_DONE = {"zh": "做完了。", "en": "Done."}
SAY_DECLINED = {
    "zh": "好的，没有提交。",
    "en": "OK, I didn't submit it.",
}  # cancelled in the page
SAY_UNFINISHED = {
    "zh": "这个任务没有做完，我先停在这里。",
    "en": "I couldn't finish this task, so I stopped here.",
}  # the step limit
SAY_FAILED = {
    "zh": "执行出错了，任务没有做完。",
    "en": "Something went wrong, and the task did not finish.",
}
SAY_STOPPED_OFFLINE = {
    "zh": "刚才连接断了一下，没听清你说的话，我先把任务停下了。",
    "en": "The connection dropped for a moment and I may have missed what you said, so I stopped the task.",
}


class Throttle:
    """Lets a progress note through at most once per period."""

    def __init__(self, period: float) -> None:
        self.period, self.last = period, 0.0

    def ready(self) -> bool:
        now = time.monotonic()
        if now - self.last >= self.period:
            self.last = now
            return True
        return False
