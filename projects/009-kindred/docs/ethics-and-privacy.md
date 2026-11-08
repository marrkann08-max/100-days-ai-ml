# Ethics, consent and privacy

A system that talks to people living with dementia, films them and stores what they say needs to earn trust
before it needs to be clever. This page sets out what the prototype does, and what it deliberately leaves
for the research team, the partner and an ethics board to decide.

## Principles built into the code

| Principle | How it is enforced |
|---|---|
| **Consent first, by scope** | `consents` records what is allowed (`transcripts`, `audio`, `video`, `face_features`, `analysis`, `likeness`). A session snapshots the scopes when it starts, and every repository checks the snapshot before writing. Tests cover each scope. |
| **Substitute decision-makers** | `granted_by` records who consented: "self" or the substitute decision-maker's relationship (in Ontario, typically an attorney for personal care under the *Substitute Decisions Act*). Consent records are append-only; withdrawal adds a timestamp. |
| **Withdrawal is immediate** | `python -m kindred withdraw <person>` stamps every active record; later sessions start with no scopes and record nothing personal. |
| **Data minimisation** | Face analysis stores 14 blendshape channels and head angles, never frames. Raw audio is stored only with the `audio` scope. The research export leaves out names, ids, absolute times and, by default, transcripts. |
| **Encryption at rest** | Transcripts are encrypted with a Fernet field key kept outside the database. A database dump alone does not reveal what anyone said. |
| **Retention limits** | TTL indexes delete face features (180 days) and transcripts (365 days) automatically; media carries an expiry date and `kindred retention` purges it. All periods are settings. |
| **Local by default** | MongoDB binds to localhost; speech recognition (Whisper) and face tracking (MediaPipe) run on the device. Only the conversation text goes to the language-model API, and the offline backend avoids even that. |
| **Likeness needs its own consent** | A photo avatar can only be saved for a person who granted `likeness`. The code refuses otherwise. |
| **Honesty** | The companion is instructed never to claim to be a real person or family member, and to say it is a computer companion if asked. |
| **Safety does not depend on the model** | Help requests, pain, falls and distress are detected by deterministic rules and raise caregiver alerts regardless of what the language model says. The model can add alerts but cannot suppress them. |
| **Not a diagnosis** | Every report states that the measures are descriptive and not a clinical assessment, and frames them against the person's own baseline. |

## Conversation guidelines

The companion follows widely published advice on communicating with people living with dementia: short
sentences, one question at a time, simple choices, never correcting or arguing, never quizzing memory, answering
repeated questions as if for the first time, acknowledging feelings before redirecting, and reminiscing about
long-term memories. These rules are given to the model *and* enforced afterwards by a deterministic filter
(`kindred/dialogue/policy.py`), with tests for each rule.

## Known limitations and risks

- **Speech recognition and older voices.** Whisper's accuracy drops for older, slower, softer or accented speech,
  and for speech affected by dementia itself. Errors flow into the language markers. Any real deployment needs an
  accuracy check on the target population.
- **Lexicon-based affect is crude.** The valence and distress lexicons are small and English-only. They are
  tuned to over-alert rather than miss distress, so expect false alarms.
- **Facial expression is not emotion.** Reduced facial expressivity is common in some dementias and in
  Parkinson's disease, so a lack of smiling does not mean low mood.
- **The markers are not validated here.** Speech rate, pausing, lexical diversity and repetition are reported in
  the research literature, but nothing in this prototype has been validated clinically. Reports show trends
  for discussion only.
- **Synthetic data.** All numbers and figures in this repository come from `kindred demo` and are flagged as
  synthetic. No real person's data was used.

## Questions for the research team and partner

1. **Whose likeness?** Is it acceptable for the AI to speak through a family member's face when that family member
   is not present? The prototype allows a photo avatar in both modes. A conservative policy would allow a real
   person's likeness only in *puppet* mode (when that person is actually speaking) and use the stylised
   companion face for AI conversations.
2. **Disclosure and assent.** How is the person living with dementia told, in a way they can understand, that they
   are speaking to a computer, and how is ongoing assent (not just the substitute decision-maker's consent) observed?
3. **Alert routing.** Which staff receive alerts, how fast, and what happens after hours?
4. **Data residency.** Must the language-model call be replaced by an on-premises model for the partner's privacy
   obligations (PHIPA)? The `ConversationBackend` interface makes that a contained change.
5. **Research use.** Which scopes does the research protocol need, and for how long? The defaults keep the minimum.
