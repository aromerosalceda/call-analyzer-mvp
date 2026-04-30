from flask import Flask, render_template, render_template_string, request, redirect, url_for, make_response, abort
import os
import json
from datetime import datetime
import time
import torchaudio
import requests
from pydub import AudioSegment
from rapidfuzz import fuzz
from openai import OpenAI

# Check for API key
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("🔑 Missing OPENAI_API_KEY environment variable. Please add it in the Secrets tab.")

def transcribe_with_assemblyai(audio_path):
    assembly_url = "https://api.assemblyai.com/v2"
    headers = {
        "authorization": os.getenv("ASSEMBLYAI_API_KEY")
    }

    print("🎯 Uploading audio to AssemblyAI...")
    with open(audio_path, "rb") as audio:
        upload_response = requests.post(
            f"{assembly_url}/upload",
            headers=headers,
            data=audio
        )

    if upload_response.status_code != 200:
        raise Exception("Upload failed")

    audio_url = upload_response.json()["upload_url"]

    # Start transcription
    transcript_response = requests.post(
        f"{assembly_url}/transcript",
        json={"audio_url": audio_url, "speaker_labels": True},
        headers=headers
    )

    transcript_id = transcript_response.json()["id"]
    polling_endpoint = f"{assembly_url}/transcript/{transcript_id}"

    # Poll for completion
    while True:
        response = requests.get(polling_endpoint, headers=headers).json()
        status = response["status"]

        if status == "completed":
            print("✅ Transcription completed")
            print("AssemblyAI response keys:", response.keys())
            return response
        elif status == "error":
            raise Exception("Transcription failed")

        print("⏳ Waiting for transcript...")
        time.sleep(3)


# Initialize OpenAI client
client = OpenAI()

def contains_fuzzy(text, phrases, threshold=80):
    matches = []
    for phrase in phrases:
        score = fuzz.partial_ratio(phrase, text.lower())
        if score >= threshold:
            matches.append(phrase)
    return matches

app = Flask(__name__, static_folder='static', static_url_path='/static')
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Make sure upload folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

@app.route('/')
def upload_form():
    return render_template('upload.html')

@app.route('/', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return "No file part"

    file = request.files['file']
    if file.filename == '':
        return "No selected file"

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    return f"✅ File uploaded: {file.filename}"

@app.route('/transcribe', methods=['POST'])
def transcribe_audio():
    print("🚀 Hit /transcribe route")

    file = request.files['file']
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)
    print("✅ File saved to:", filepath)

    from pydub.utils import mediainfo
    info = mediainfo(filepath)
    duration_seconds = float(info['duration'])
    duration_minutes = round(duration_seconds / 60, 2)
    cost = round(duration_minutes * 0.006, 4)

    print(f"🧾 Audio duration: {duration_minutes} min")
    print(f"💸 Estimated cost: ${cost}")

    try:
        skip_menu = 'skip_menu' in request.form
        response = transcribe_with_assemblyai(filepath)

        # Get utterances and apply menu filtering if needed
        utterances = response['utterances']

        print("\n📢 Raw Utterances:")
        for u in response['utterances']:
            print(f"Speaker: {u['speaker']} — {u['text']}")
        print()

        if skip_menu:
            utterances = remove_menu_voice_lines(utterances)

        # Step 1: Build a word count per speaker
        from collections import defaultdict

        speaker_word_counts = defaultdict(int)
        for u in utterances:
            speaker_word_counts[u['speaker']] += len(u['text'].split())

        # Step 2: Sort speakers by word count
        sorted_speakers = sorted(speaker_word_counts.items(), key=lambda x: x[1], reverse=True)

        # Step 3: Pick most likely freight rep — ONLY if they spoke more than 30 words
        rep_speaker = sorted_speakers[0][0] if sorted_speakers[0][1] > 30 else None

        # Step 4: If no rep detected, show a clear error
        if not rep_speaker:
            return "⚠️ Could not confidently identify sales rep in this recording. Please upload a different call."

        # Step 5: Build rep transcript
        rep_lines = [u['text'] for u in utterances if u['speaker'] == rep_speaker]
        rep_transcript = " ".join(rep_lines)

        print(f"🧠 Cortex assigned Speaker {rep_speaker} as the Freight Rep ({speaker_word_counts[rep_speaker]} words)")

        print("\n📝 Final Rep Transcript:")
        print(rep_transcript[:500])

        if not rep_transcript.strip():
            print("⚠️ Warning: No rep lines found in transcript!")
            return "Error: No sales rep dialogue found in recording", 400

        # Reconstruct full conversation with correct speaker labels
        full_transcript = ""
        for u in utterances:
            label = "Rep" if u['speaker'] == rep_speaker else "Prospect"
            full_transcript += f"{label}: {u['text']}\n"
        print("\n📑 Full Conversation Transcript:")
        print(full_transcript)

        # Format conversation for HTML display
        full_conversation = []
        for u in utterances:
            speaker_label = "Rep" if u['speaker'] == rep_speaker else "Prospect"
            if u['text'].strip():
                formatted_line = f'<p><strong>{speaker_label}:</strong> "{u["text"]}"</p>'
                full_conversation.append(formatted_line)

        response_text = '\n'.join(full_conversation)

        # Get GPT coaching feedback
        gpt_summary = generate_gpt_coaching(utterances)
    except Exception as e:
        print("🛑 Transcription failed:", e)
        return "Transcription failed. Please try again."

    # 🧼 Temporarily capture all speaker lines
    rep_lines = [u['text'] for u in utterances]
    cleaned_rep_text = ' '.join(rep_lines)

    print("🔍 All utterance lines:", rep_lines[:5])
    print("\n📝 Cleaned Rep Transcript:")
    print(cleaned_rep_text)

    if not cleaned_rep_text.strip():
        print("⚠️ Warning: Cleaned transcript is empty!")
        return "Error: No valid text remained after cleaning. Please check the audio file."

    sections = analyze_by_section(cleaned_rep_text)

    # Get audio duration
    info = mediainfo(filepath)
    duration_seconds = float(info['duration'])
    duration_minutes = round(duration_seconds / 60, 2)
    cost = round(duration_minutes * 0.006, 4)

    # Convert cleaned lines to single transcript and analyze
    rep_transcript = " ".join(cleaned_rep_text)
    if not rep_transcript.strip():
        return "No valid rep transcript found.", 400

    # Get GPT coaching feedback
    objective = request.form.get('objective')
    if objective == "Other":
        objective = request.form.get("custom_objective")
    gpt_summary = generate_gpt_coaching(utterances, objective)

    # Analyze with Cortex and get feedback sections
    sections = analyze_by_section(rep_transcript)

    # Debug output to inspect sections structure
    print("\n=== DEBUG: SECTIONS ANALYSIS ===")
    for phase, data in sections.items():
        print(f"\n{phase}:")
        print(f"Text length: {len(data['text'])} chars")
        print(f"Feedback items: {len(data['feedback'])}")
        print("Feedback tags:")
        for tag in data['feedback']:
            print(f"  - {tag}")
    print("===============================\n")

    feedback = []
    for section in sections.values():
        feedback.extend(section.get("feedback", []))

    # Build usage entry
    usage_entry = {
        "filename": file.filename,
        "timestamp": datetime.utcnow().isoformat(),
        "duration_minutes": duration_minutes,
        "estimated_cost": cost,
        "insights": sum(len(s["feedback"]) for s in sections.values())
    }

    # Save to usage_log.json
    log_path = "usage_log.json"
    logs = []
    if os.path.exists(log_path):
        with open(log_path, "r") as f:
            try:
                logs = json.load(f)
            except Exception:
                logs = []
    logs.append(usage_entry)
    with open(log_path, "w") as f:
        json.dump(logs, f, indent=2)

    return render_template('result.html',
                           sections=sections,
                           gpt_summary=gpt_summary,
                           feedback=feedback,
                           utterances=utterances,
                           rep_speaker=rep_speaker)


def remove_menu_voice_lines(utterances):
    menu_keywords = [
        "this call is being recorded",
        "press zero",
        "you may dial it now",
        "thank you for calling",
        "phone rings",
        "automated message"
    ]
    return [u for u in utterances if all(k not in u['text'].lower() for k in menu_keywords)]


@app.route('/download_report', methods=['POST'])
def download_report():
    from weasyprint import HTML

    transcript = request.form.get('transcript')
    gpt_summary = request.form.get('gpt_summary')
    feedback_blocks = request.form.getlist('feedback')

    html_template = '''
    <html>
    <head>
      <style>
        body { font-family: 'Segoe UI', sans-serif; background-color: #1a1c2e; color: #e1e5ee; padding: 40px; }
        section { border: 1px solid rgba(255,255,255,0.1); border-radius: 8px; padding: 20px; margin: 20px 0; page-break-inside: avoid; }
        @page { margin: 1cm; size: letter; @bottom-right { content: counter(page); } }
        header { text-align: center; margin-bottom: 40px; }
        header img { height: 60px; }
        .tagline { font-size: 14px; color: #a0aec0; margin-top: 10px; }
        .call-details { font-size: 14px; color: #a0aec0; margin-top: 15px; padding-top: 10px; border-top: 1px solid rgba(255,255,255,0.1); }
        h1, h2 { color: #ffffff; }
        .feedback-box { background-color: #2a2d4a; border-left: 4px solid #4299e1; padding: 12px 18px; margin: 10px 0; border-radius: 6px; }
        .transcript { background: #2d3748; border-radius: 6px; padding: 12px; font-family: monospace; white-space: pre-wrap; color: #e2e8f0; }
        footer { text-align: center; margin-top: 40px; font-size: 12px; color: #a0aec0; }
        footer img { height: 30px; margin-top: 8px; opacity: 0.6; }
      </style>
    </head>
    <body>
      <header>
        <img src="{{ nuedge_logo }}">
        <div class="tagline">Where freight agents evolve</div>
        {% if call_date or rep_name %}
        <div class="call-details">
          {% if call_date %}Call Date: {{ call_date }}{% endif %}
          {% if call_date and rep_name %} | {% endif %}
          {% if rep_name %}Sales Rep: {{ rep_name }}{% endif %}
        </div>
        {% endif %}
      </header>
      <h1>NuEdge Coaching Report</h1>
      <section>
        <h2>🧠 Cortex Insights</h2>
        <div class="feedback-box">{{ gpt_summary }}</div>
      </section>
      <section>
        <h2>🎯 Coaching Tags</h2>
        {% for item in feedback %}<div class="feedback-box">{{ item }}</div>{% endfor %}
      </section>
      <section>
        <h2>🗣️ Full Call Transcript</h2>
        <div class="transcript">{{ transcript }}</div>
      </section>
      <footer>
        <div>Powered by <strong>Cortex™</strong> — The Emotional Intelligence Engine</div>
        <img src="{{ cortex_logo }}">
      </footer>
    </body>
    </html>
    '''

    base_url = request.url_root.rstrip('/')
    rendered_html = render_template_string(
        html_template,
        transcript=transcript,
        gpt_summary=gpt_summary,
        feedback=feedback_blocks,
        nuedge_logo=f"{base_url}/static/nuedge_logo.png",
        cortex_logo=f"{base_url}/static/cortex_logo.png"
    )

    pdf = HTML(string=rendered_html).write_pdf()
    response = make_response(pdf)
    response.headers['Content-Type'] = 'application/pdf'
    response.headers['Content-Disposition'] = 'attachment; filename=nuedge_report.pdf'
    return response


def generate_gpt_coaching(utterances, call_objective=None):
    from openai import OpenAI
    client = OpenAI()

    # Extract rep's lines (Speaker B is the rep by convention)
    rep_lines = [u['text'] for u in utterances if u['speaker'] == 'B']
    rep_transcript = "\n".join(rep_lines).strip()

    print("\n=== DEBUG: TRANSCRIPT BUILDING ===")
    print("Number of rep lines:", len(rep_lines))
    print("First 3 rep lines:", rep_lines[:3])
    print("\nFinal rep transcript:", rep_transcript[:200] + "...")
    print("Word count:", len(rep_transcript.split()))
    print("=====================================\n")

    if not rep_transcript.strip():
        rep_transcript = "No rep transcription was available."
        return "⚠️ Not enough data to provide meaningful coaching. Please upload a longer rep interaction."

    if len(rep_transcript.split()) < 15:
        return "This one was a bit short for full coaching, but you're modeling good tone and posture. Once you've got a few more turns in the call, Cortex will dig deeper into your question flow and emotional pacing."

    objective_context = f"This was a {call_objective} call." if call_objective else ""

    prompt = f"""You are Cortex™, the emotionally intelligent coaching engine behind the NuEdge Sales Principles — a freight-specific framework that helps reps communicate with more clarity, calm, and strategic control.

NuEdge Sales Principles are built on freight-specific emotional intelligence. Key tenets include:
- Calm pattern interruption and grounded openers
- Neutral, low-status framing (no assuming or pitching early)
- Visual, nature-based language to reduce resistance
- Freight-native examples (e.g., rigging, hot shot loads, fallouts)
- Soft postures like "Would it be crazy to…" or "Just curious…"

Avoid hype, scripts, or hard closes. NuEdge teaches reps to stay emotionally detached, curious, and conversational — not transactional.

{objective_context}

Below is the rep's side of the conversation from that call:

---

{rep_transcript}

---

Your job is to coach the rep by identifying 2–4 key opportunities or wins from this call.

Respond in a friendly, freight-savvy tone. Avoid corporate buzzwords or sales clichés.

Focus your coaching on:
- Pattern interruption (did the rep break expectations?)
- Framing (did they create contrast, avoid pitching too soon?)
- Emotional pacing (did they match or lead the prospect's tone?)
- Strategic detachment (did they stay calm, neutral, and consultative?)
- Freight-native value framing (did they speak in real-world, shipper language?)

If helpful, reference a line the rep used and suggest how to NuEdge it.

Refer to NuEdge Sales Principles when needed — do not mention NEPQ or any other system by name.
Keep it human, freight-relevant, and practical.
"""

    try:
        import markdown
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        md_text = response.choices[0].message.content.strip()
        md_text = md_text.replace("1.", "\n\n1.").replace("2.", "\n\n2.").replace("3.", "\n\n3.")
        return markdown.markdown(md_text)
    except Exception as e:
        print("❌ GPT error:", e)
        return "Coaching feedback could not be generated."


def analyze_by_section(text):
    words = text.split()
    total_words = len(words)

    intro = " ".join(words[:int(total_words * 0.2)])
    discovery = " ".join(words[int(total_words * 0.2):int(total_words * 0.7)])
    close = " ".join(words[int(total_words * 0.7):])

    def analyze(text):
        from rapidfuzz import fuzz

        def contains_fuzzy(text, phrases, threshold=80):
            matches = []
            for phrase in phrases:
                score = fuzz.partial_ratio(phrase, text.lower())
                if score >= threshold:
                    matches.append(phrase)
            return matches

        def highlight_matches(text, phrases, color):
            for phrase in phrases:
                if phrase.lower() in text.lower():
                    text = text.replace(phrase, f"<mark style='background-color:{color};'>{phrase}</mark>")
            return text

        no_qs = ["would you be opposed", "would it be crazy", "is it out of line", "would it be unreasonable"]
        soft_closers = ["not sure if this is relevant", "tell me if I'm off", "curious"]
        emotion_triggers = ["frustrated", "stuck", "trying", "pressure", "stress"]

        feedback = []
        no_hits = contains_fuzzy(text, no_qs)
        soft_hits = contains_fuzzy(text, soft_closers)
        emo_hits = contains_fuzzy(text, emotion_triggers)

        if no_hits:
            feedback.append(f"✅ NuEdge-style openers detected: {', '.join(no_hits)}")
        if soft_hits:
            feedback.append(f"💡 Soft NuEdge closers used: {', '.join(soft_hits)}")
        if emo_hits:
            feedback.append(f"🧠 Cortex-triggered emotional cues: {', '.join(emo_hits)}")

        highlighted_text = text
        highlighted_text = highlight_matches(highlighted_text, no_qs, "lightgreen")
        highlighted_text = highlight_matches(highlighted_text, soft_closers, "lightblue")
        highlighted_text = highlight_matches(highlighted_text, emotion_triggers, "gold")

        score = len(no_hits) + len(soft_hits) + len(emo_hits)
        feedback.append(f"🎯 NuEdge Section Score: {score}/9")

        return {"text": highlighted_text, "feedback": feedback}

    return {
        "Intro": analyze(intro),
        "Discovery": analyze(discovery),
        "Close": analyze(close)
    }


@app.route('/cortex_feedback', methods=['POST'])
def cortex_feedback():
    line = request.form.get('line')
    objective = request.form.get("objective")
    if objective == "Other":
        objective = request.form.get("custom_objective")

    prompt = f"""
You are Cortex™, the emotionally intelligent coaching engine behind the NuEdge Sales Principles — a freight-specific framework that helps reps communicate with more clarity, calm, and strategic control.

Below is a specific line from the rep's call. Coach them on it.

---

{line}

---

Respond in a friendly, freight-savvy tone. Avoid corporate buzzwords or sales clichés.

Focus on:
- Pattern interruption
- Framing
- Emotional pacing
- Strategic detachment
- Freight-native value framing

Refer to NuEdge Sales Principles when needed.
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        feedback = response.choices[0].message.content
    except Exception as e:
        print("❌ GPT error:", e)
        feedback = "Coaching feedback could not be generated."

    return feedback


@app.route('/admin')
def admin_dashboard():
    log_path = "usage_log.json"
    logs = []
    if os.path.exists(log_path):
        with open(log_path) as f:
            try:
                logs = json.load(f)
            except Exception:
                logs = []

    total_calls = len(logs)
    total_minutes = round(sum(l.get("duration_minutes", 0) for l in logs), 2)
    total_cost = round(sum(l.get("estimated_cost", 0) for l in logs), 4)
    total_insights = sum(l.get("insights", 0) for l in logs)

    return render_template('admin.html',
                           logs=logs,
                           total_calls=total_calls,
                           total_minutes=total_minutes,
                           total_cost=total_cost,
                           total_insights=total_insights)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
