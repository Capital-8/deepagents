# Privacy mode

An operator can send `/privacy on` to keep new text turns in memory and disable
LangSmith tracing for everyone in the current DM or thread. **Wait for confirmation
before sending sensitive text.** Anyone admitted to the conversation can send
`/privacy` to check the privacy, tracing, and history settings.

In Slack DMs, use `/talon privacy on`. In Slack or Discord threads, mention
the bot with `@Talon /privacy on`. Discord also offers `/privacy` as a slash
command in the thread.

## Context and retention

Switching modes starts a fresh session. Repeating the current setting preserves
context. Talon keeps private follow-ups in memory and omits them from saved
conversation history. For long chats, use `/new` to clear context. Both `/new`
and a restart clear private context and keep privacy on.

An operator can send `/privacy off` to restore the host's tracing and history
settings. To prevent replay of private text, Talon omits channel-provided thread
history from model context in Slack and Discord threads that have used privacy
mode, even after exit or restart.

Earlier records and external actions remain intact. Your chat platform, model
provider, and external services may still retain data.

## Limits

- Private chat is text only. Attachments, workers, history tools, file access,
  external tools, new goals, and scheduling are unavailable.
- Existing goals and scheduled jobs continue independently. Leave privacy mode
  before replying to prompts from persistent goals.
- Custom middleware and [hooks](HOOKS.md) that require a transcript can prevent
  private turns.
- If you run the WhatsApp bridge separately, upgrade it alongside Talon.
  Older bridges save attachments before Talon can check privacy.
