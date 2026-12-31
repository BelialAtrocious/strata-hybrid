import { Plugin } from "@opencode/plugin"

const backends = [
  { providerID: "strata-hybrid", endpoint: "http://127.0.0.1:8179/v1", name: "Strata-Hybrid" },
]

// These controls are owned by each Strata run config. OpenCode supplies only the
// selected reasoning effort, matching the Strata-Hybrid backend integration.
const backendFields = [
  "temperature", "top_p", "top_k", "min_p", "typical_p", "seed",
  "repetition_penalty", "repeat_penalty", "presence_penalty", "frequency_penalty",
  "max_tokens", "max_completion_tokens", "max_output_tokens", "n_predict",
  "reasoning_budget_tokens", "thinking_budget", "enable_thinking", "preserve_thinking",
  "context", "context_length", "num_ctx", "stop", "stop_sequences",
]

export default Plugin.define({
  id: "strata-hybrid",
  async setup(ctx) {
    for (const backend of backends) {
      await ctx.session.hook("http.request", async (event) => {
        if (event.request.method !== "POST") return
        let body: Record<string, unknown>
        try {
          body = await event.request.clone().json() as Record<string, unknown>
        } catch {
          return
        }
        const selected = String(body.model).toLowerCase()
        const index = await fetch(`${backend.endpoint}/models`, { signal: AbortSignal.timeout(5000) })
        if (!index.ok) throw new Error(`Strata /models: HTTP ${index.status}`)
        const ids = (await index.json()).data.map((m: { id: string }) => m.id.toLowerCase())
        if (!ids.includes(selected) && !(selected === 'qwen4-35b-a3b' && ids.includes(selected + '-gguf'))) {
          throw new Error(`Strata 正在运行 ${ids.join(', ')}，请切换模型后新建会话（当前 ${selected}）`)
        }
        const effort = body.reasoning_effort ?? (body.reasoning as { effort?: string })?.effort
        if (effort) body.reasoning_effort = effort
        for (const key of backendFields) delete body[key]
        delete body.chat_template_kwargs
        delete body.reasoning
        const headers = new Headers(event.request.headers)
        headers.delete("content-length")
        event.request = new Request(event.request, { headers, body: JSON.stringify(body) })
      }, { providerID: backend.providerID })
    }
  },
})
