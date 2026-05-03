import re
from collections import Counter

def detect_and_parse(text: str, target_user: str = None):
    """
    Auto-detect format and extract messages.
    Supports: WhatsApp, ChatGPT exports, Telegram, Discord,
              plain copy-paste (one message per line), iMessage, etc.
    Returns: (messages, detected_user, all_senders, format_name)
    """

    # ── 1. WhatsApp ──────────────────────────────────────────────────────────
    # 12/04/2024, 3:45 PM - Name: message
    # 12/04/2024, 15:45 - Name: message
    wa_pattern = re.compile(
        r'(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}),?\s*'
        r'(\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AP]M)?)\s*[-–]\s*'
        r'([^:]+):\s*(.*)'
    )
    wa_matches = wa_pattern.findall(text)
    if len(wa_matches) > 10:
        messages = []
        for date, time, sender, content in wa_matches:
            content = content.strip()
            if content in ['<Media omitted>', 'This message was deleted', '']:
                continue
            messages.append({'sender': sender.strip(), 'content': content})
        if messages:
            return _finalize(messages, target_user, 'WhatsApp')

    # ── 2. Telegram ──────────────────────────────────────────────────────────
    # [12.04.2024 15:45] Name: message
    tg_pattern = re.compile(
        r'\[\d{1,2}\.\d{1,2}\.\d{4}\s+\d{1,2}:\d{2}\]\s*([^:]+):\s*(.*)'
    )
    tg_matches = tg_pattern.findall(text)
    if len(tg_matches) > 10:
        messages = [{'sender': s.strip(), 'content': c.strip()}
                    for s, c in tg_matches if c.strip()]
        if messages:
            return _finalize(messages, target_user, 'Telegram')

    # ── 3. Discord ───────────────────────────────────────────────────────────
    # Username — Today at 3:45 PM\nmessage text
    dc_pattern = re.compile(
        r'^(.+?)\s*[—–-]\s*(?:Today|Yesterday|\d{1,2}/\d{1,2}/\d{4})\s+at\s+\d{1,2}:\d{2}\s*[AP]M',
        re.MULTILINE
    )
    dc_matches = dc_pattern.findall(text)
    if len(dc_matches) > 5:
        lines = text.split('\n')
        messages = []
        current_sender = None
        for line in lines:
            m = dc_pattern.match(line)
            if m:
                current_sender = m.group(1).strip()
            elif current_sender and line.strip():
                messages.append({'sender': current_sender, 'content': line.strip()})
        if messages:
            return _finalize(messages, target_user, 'Discord')

    # ── 4. ChatGPT / Claude export ───────────────────────────────────────────
    # "You:" or "ChatGPT:" or "Assistant:" or "Human:" or "User:" labels
    ai_pattern = re.compile(
        r'^(You|Human|User|ChatGPT|Assistant|Claude|GPT|AI)\s*:\s*(.+)',
        re.MULTILINE | re.IGNORECASE
    )
    ai_matches = ai_pattern.findall(text)
    if len(ai_matches) > 3:
        messages = []
        for sender, content in ai_matches:
            content = content.strip()
            if content:
                messages.append({'sender': sender.strip(), 'content': content})
        if messages:
            # For AI chats, clone the human side
            human_labels = {'you', 'human', 'user'}
            human_msgs = [m for m in messages
                          if m['sender'].lower() in human_labels]
            if human_msgs:
                # Force target to human side
                senders = list(set(m['sender'] for m in messages))
                human_sender = human_msgs[0]['sender']
                return _finalize(messages, human_sender, 'ChatGPT/AI Chat')

    # ── 5. iMessage / SMS style ──────────────────────────────────────────────
    # [3:45 PM] Name: message
    ims_pattern = re.compile(
        r'\[\d{1,2}:\d{2}(?::\d{2})?\s*[AP]M\]\s*([^:]+):\s*(.*)'
    )
    ims_matches = ims_pattern.findall(text)
    if len(ims_matches) > 5:
        messages = [{'sender': s.strip(), 'content': c.strip()}
                    for s, c in ims_matches if c.strip()]
        if messages:
            return _finalize(messages, target_user, 'iMessage/SMS')

    # ── 6. "Name: message" plain format ─────────────────────────────────────
    # Works for many copy-paste exports
    named_pattern = re.compile(r'^([A-Z][a-zA-Z\s]{1,30}):\s+(.{5,})', re.MULTILINE)
    named_matches = named_pattern.findall(text)
    if len(named_matches) > 10:
        messages = [{'sender': s.strip(), 'content': c.strip()}
                    for s, c in named_matches if c.strip()]
        if messages:
            return _finalize(messages, target_user, 'Named Chat')

    # ── 7. Plain text fallback ───────────────────────────────────────────────
    # No sender info — treat entire text as one person's messages
    lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 3]
    # Filter out lines that look like timestamps or metadata
    lines = [l for l in lines if not re.match(r'^[\d\[\]\-\/:,\s]+$', l)]
    if lines:
        messages = [{'sender': 'User', 'content': l} for l in lines]
        return _finalize(messages, 'User', 'Plain Text')

    return [], None, [], 'Unknown'


def _finalize(messages, target_user, fmt):
    """Pick target user and return clean split."""
    all_senders = list(set(m['sender'] for m in messages))

    if not target_user:
        senders = Counter(m['sender'] for m in messages)
        target_user = senders.most_common(1)[0][0]

    user_messages = [m['content'] for m in messages if m['sender'] == target_user]
    return user_messages, target_user, all_senders, fmt