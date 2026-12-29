"""Terminal demo."""
from src.agents import ManagerAgent

manager = ManagerAgent()
mode_label = f"Groq ({manager.llm.model})" if manager.llm.is_configured() else "Offline (no GROQ_API_KEY)"
print(f"Retail AI Assistant ready — {mode_label}. Type a question (or 'exit').")
while True:
    try:
        q = input("\n> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if q.lower() in {"exit", "quit"}:
        break
    if q:
        r = manager.ask(q)
        badge = "AI" if r["mode"] == "ai" else "Offline"
        if r.get("cached"):
            badge += " · Cached"
        print(f"[{badge} | {' -> '.join(r['trace'])} | tokens={r['tokens']['total']}]")
        if r.get("fallback_reason"):
            print(f"(Fallback: {r['fallback_reason']})")
        print(r["answer"])
