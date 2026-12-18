
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

STANDARD_PAYLOAD_KB = 50.0  # retained only as a legacy/documentation constant
QUEUE_BUDGET_FRACTION = 0.05
REQUEST_FOOTPRINT_KB = 200.0
CPU_TARGET_UTIL = 0.70
MAX_NODES = 20
# RAM planning uses a concurrency-derived working-set requirement.
# 5% remains reserved for the downstream queue-budget abstraction.
LOW_CONF_MARGIN = 0.25
RAM_WORKING_FRACTION = 1.0 - QUEUE_BUDGET_FRACTION
MODEL2_LOAD_SCALE = 5900.85 / 394.0

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import SGDClassifier


TASK_COMPLEXITY = {
    "web_api":1.0, "database":1.4, "cache":0.8, "mqtt":0.6,
    "object_detection":12.0, "image_classification":6.0, "ocr":5.0,
    "speech_to_text":10.0, "video_transcoding":15.0, "video_streaming":9.0,
    "image_processing":4.0, "log_processing":1.8, "text_processing":2.0,
    "compression":3.5, "fft":3.0, "matrix_compute":10.0, "monte_carlo":14.0,
    "sensor_aggregation":0.7, "file_service":2.5, "cluster_monitoring":1.2,
    "model_inference":8.0, "map_reduce":7.0,
    "camera_to_database_pipeline":16.0, "sensor_to_database_pipeline":2.5,
    "api_cache_database_pipeline":3.0, "multimodal_ai_pipeline":18.0,
    # v2.5 new workload families. Values are planner workload multipliers,
    # not hardware-measured service rates.
    "image_segmentation":14.0, "speech_synthesis":12.0, "audio_classification":8.0,
    "nlp_classification":5.0, "translation":10.0, "summarization":12.0,
    "llm_inference":18.0, "recommendation":6.0, "time_series_forecasting":7.0,
    "anomaly_detection":5.0, "graph_processing":9.0, "video_processing":12.0,
    "scientific_simulation":16.0, "numerical_optimization":10.0,
    "etl_data_processing":5.5, "encryption":4.5, "signal_processing":6.0,
    "scientific_engineering_workloads":11.0,
}

TASK_KEYWORDS = {
    "web_api": ["api","http","https","web server","webservice","endpoint","requests","request/sec","rps","rest","backend","application server","service call","route"],
    "database": ["database","db ","sql","query","queries","qps","postgres","mysql"],
    "cache": ["cache","redis","cached lookup"],
    "mqtt": ["mqtt","telemetry","message broker","publish/subscribe","pub/sub","device updates","iot broker"],
    "sensor_aggregation": ["sensor data","sensor aggregation","sensor messages","iot sensor","telemetry readings","field measurements"],
    "object_detection": ["object detection","detect objects","camera feed","camera stream","people detection","vehicle detection","spot people","spot vehicles","locate objects","find objects"],
    "image_classification": ["classify images","image classification","image classifier","image recognition"],
    "ocr": ["ocr","optical character","scanned page","scanned pages","scanned document","scanned documents","printed text","read characters","character recognition"],
    "speech_to_text": ["speech-to-text","speech to text","transcription","transcribe","audio transcription"],
    "video_transcoding": ["transcode","transcoding","video encoding"],
    "video_streaming": ["video stream","live video","streaming video","video segments","video chunks","playback","viewers","live channel"],
    "image_processing": ["image processing","process images","resize images","image requests"],
    "log_processing": ["logs","log events","log processing"],
    "text_processing": ["text processing","text jobs","text requests"],
    "compression": ["compress","compression"],
    "fft": ["fft","fast fourier","signal transform"],
    "matrix_compute": ["matrix","matrix computation","linear algebra"],
    "monte_carlo": ["monte carlo","random sampling simulation","stochastic monte carlo"],
    "file_service": ["file service","file requests","shared files","file server"],
    "cluster_monitoring": ["monitoring","monitor hosts","metrics per host","telemetry monitoring"],
    "model_inference": ["ml inference","model inference","image inference","ai inference","inference requests"],
    "map_reduce": ["mapreduce","map reduce","distributed mapreduce"],
}

# v2.5 task-specific lexical anchors. These are used both as TF-IDF hints and
# as deterministic high-specificity production overrides. Broad generic words
# (for example "simulation" or "processing") are intentionally handled with
# contextual phrases rather than being allowed to dominate unrelated classes.
TASK_KEYWORDS.update({
    "image_segmentation": ["image segmentation", "semantic segmentation", "instance segmentation", "pixel segmentation", "pixel-wise labeling", "pixel wise labeling", "mask generation", "image masks", "region labeling", "segment images", "segment the image", "separate image regions"],
    "speech_synthesis": ["speech synthesis", "text to speech", "text-to-speech", "tts", "voice synthesis", "speech generation", "synthesize speech", "generate spoken audio", "text into speech"],
    "audio_classification": ["audio classification", "sound classification", "acoustic classification", "sound event classification", "audio tagging", "sound recognition", "classify audio", "classify sounds"],
    "nlp_classification": ["nlp classification", "text classification", "natural language classification", "intent classification", "topic classification", "sentiment classification", "document classification", "classify text", "classify messages", "route by intent", "route messages into queues", "route support tickets", "sort support messages", "assign messages to queues", "place tickets into queues", "label complaints", "support queue routing"],
    "translation": ["machine translation", "language translation", "translate text", "translation request", "automatic translation", "language conversion", "cross-language conversion", "convert text between languages", "source language", "target language"],
    "summarization": ["text summarization", "document summarization", "abstractive summarization", "summarize documents", "generate summaries", "produce summaries", "condense text", "text summarizer", "document digest", "key points", "short briefs", "briefing notes", "concise briefs", "executive brief", "reduce reports to briefs", "one-paragraph brief", "incident narratives", "condense narratives", "case brief"],
    "llm_inference": ["llm inference", "large language model inference", "language model serving", "llm serving", "generative model serving", "prompt inference", "text generation inference", "large language model serving", "serve a language model", "host a language model"],
    "recommendation": ["recommendation", "recommender system", "recommendation engine", "personalized recommendations", "item ranking", "content recommendation", "product recommendation", "recommend items", "suggest items", "personalized suggestions"],
    "time_series_forecasting": ["time-series forecasting", "time series forecasting", "sequence forecasting", "future-value prediction", "temporal prediction", "forecast future", "predict future readings", "forecast the next", "historical observations", "forecasting workload"],
    "anomaly_detection": ["anomaly detection", "outlier detection", "anomaly analysis", "abnormality detection", "fault detection", "novelty detection", "outlier identification", "flag anomalies", "detect abnormal", "spot outliers"],
    "graph_processing": ["graph processing", "graph analytics", "graph computation", "graph traversal", "graph algorithms", "node-edge processing", "network graph analysis", "nodes and edges", "vertices and edges", "graph workload"],
    "video_processing": ["video processing", "video analysis", "frame processing", "video frame processing", "video manipulation", "video filtering", "clip processing", "extract frames", "process video frames", "analyze footage frame by frame"],
    "scientific_simulation": ["scientific simulation", "physics simulation", "numerical simulation", "molecular dynamics", "scientific modeling", "physical system simulation", "computational experiment", "simulate a physical system", "time-step simulation", "simulation over time"],
    "numerical_optimization": ["numerical optimization", "parameter optimization", "objective minimization", "constrained optimization", "numerical solver", "optimizer workload", "optimize parameters", "minimize an objective", "search the design space", "iterative optimization"],
    "etl_data_processing": ["etl", "etl pipeline", "extract transform load", "extract-transform-load", "data pipeline", "data transformation pipeline", "batch data processing", "ingest transform load", "data preparation", "load cleaned data"],
    "encryption": ["encryption", "cryptographic processing", "encrypt data", "decrypt data", "aes encryption", "aes-style encryption", "cipher", "ciphering", "cryptographic transforms", "data encryption", "cryptography workload", "encrypt payloads", "cryptographic protection", "confidentiality transform", "protect data cryptographically"],
    "signal_processing": ["signal processing", "digital signal processing", "dsp", "signal filtering", "waveform processing", "signal analysis", "digital filtering", "spectral analysis", "filter a signal", "process waveforms", "filter sampled signals", "waveform features", "sampled microphone signals", "audio signal filtering", "vibration traces", "acoustic traces", "time-domain measurements", "sampled acoustic traces", "derive features from signals"],
    "scientific_engineering_workloads": ["scientific workload", "engineering workload", "scientific computing", "engineering computation", "technical computation", "scientific data analysis", "engineering calculations", "scientific calculations", "technical numerical workload", "engineering data processing"],
})

WORD_NUMBERS = {
    "zero":0,"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,
    "ten":10,"eleven":11,"twelve":12,"thirteen":13,"fourteen":14,"fifteen":15,"sixteen":16,
    "twenty":20,"thirty":30,"forty":40,"fifty":50,"hundred":100,"thousand":1000
}

PREF_KEYWORDS = {
    "minimum_nodes":["as few","fewest","minimize the number","minimum number","compact","minimize nodes"],
    "balanced":["balanced","balance"],
    "heterogeneous_preferred":["heterogeneous","mix of","mixed generations","mix pis","mixed pis"]
}

BURST_WORDS=["bursty","burst","bursts","spike","spikes","surge","surges","peaks","peak traffic","traffic spike","traffic surge"]


def canonicalize(text: str) -> str:
    t = text.lower()
    hints=[]
    for task, kws in TASK_KEYWORDS.items():
        if any(k in t for k in kws):
            hints.append(f"[TASK_HINT={task}]")
    for pref,kws in PREF_KEYWORDS.items():
        if any(k in t for k in kws):
            hints.append(f"[PREF_HINT={pref}]")
    if any(k in t for k in BURST_WORDS):
        hints.append("[BURST_HINT=1]")
    return t + " " + " ".join(hints)


def number_value(token: str) -> float:
    token = token.lower().replace(",", "").strip()
    if token in WORD_NUMBERS:
        return float(WORD_NUMBERS[token])
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([kmg])", token)
    if m:
        mult = {"k": 1e3, "m": 1e6, "g": 1e9}[m.group(2)]
        return float(m.group(1)) * mult
    try:
        return float(token)
    except ValueError:
        return float("nan")



def _priority_semantic_gate(text: str) -> str | None:
    """High-specificity intent resolver executed before the legacy 44-class resolver."""
    t=re.sub(r"\s+", " ", text.lower()).strip()
    def anyof(xs): return any(x in t for x in xs)
    def allof(*groups): return all(anyof(g) for g in groups)

    # Highest-priority semantic signatures for recurring collision points.
    # Composite pipelines must win over their atomic child tasks (camera/sensor -> database).
    if (anyof(["camera", "camera feed", "camera imagery", "camera pictures", "security camera", "security-camera", "security footage", "security video", "security imagery", "surveillance", "surveillance footage", "surveillance frames", "monitoring imagery"]) and
        anyof(["detect", "detection", "detected", "identify", "find", "locate", "incident", "incidents", "event", "events", "sighting", "sightings"]) and
        anyof(["database", "data store", "persist", "persistence", "save", "saved", "store", "stored", "record", "records", "log", "logged", "lookup", "retrieval", "later retrieval", "future lookup", "subsequent lookup"])):
        return "camera_to_database_pipeline"

    if (anyof(["sensor", "telemetry", "field measurements", "device measurements", "sensor readings"]) and
        anyof(["aggregate", "aggregation", "combine", "summarize", "summary", "fuse", "consolidate"]) and
        anyof(["database", "data store", "persist", "persistence", "save", "stored", "record", "records"])):
        return "sensor_to_database_pipeline"

    # Structured database operations: indexed durable relational lookups/updates are database, not log processing.
    if (anyof(["database", "sql", "relational", "relational store", "relational records", "durable relational", "persistent relational"]) and
        anyof(["indexed", "index", "indexed lookup", "lookup", "lookups", "query", "queries", "search", "searches", "read", "reads", "update", "updates", "modify", "modifications"]) and
        not anyof(["camera", "camera feed", "camera imagery", "security footage", "security imagery", "surveillance", "video feed", "vehicle detection", "object detection"])):
        return "database"

    # Recorded speech + transcript output is speech-to-text, not speech synthesis.
    if (anyof(["transcript", "transcripts", "transcribe", "transcription", "searchable text", "written transcript"]) and
        anyof(["recorded", "recording", "recordings", "voice", "spoken", "speech", "audio", "conversation", "call", "interview"]) and
        not anyof(["generate voice", "generated voice", "speak", "spoken audio", "narration from text", "text to speech"])):
        return "speech_to_text"

    # Image + written instructions jointly used by one AI step is multimodal, even without audio.
    if (anyof(["image", "photo", "photograph", "picture", "visual"]) and
        anyof(["written instructions", "written instruction", "text instructions", "written question", "text prompt", "natural-language instruction", "written request"]) and
        anyof(["together", "at the same time", "jointly", "same workflow", "one workflow", "use both", "both inputs", "same processing step", "combine"])):
        return "multimodal_ai_pipeline"

    # Cache: residency + duplicate-request avoidance + origin/backend bypass.
    if (anyof(["resident", "resident in memory", "in memory", "warm in ram", "warm in memory", "hot response", "hot responses", "popular answer", "popular answers", "popular response", "popular responses"]) and
        anyof(["duplicate requests", "identical requests", "repeated requests", "repeat requests", "same request", "later requests", "follow-up requests", "follow up requests"]) and
        anyof(["origin", "source service", "origin service", "backend", "underlying service", "do not hit", "without reaching", "bypass"])):
        return "cache"

    # Live broadcast/continuous audience delivery is video streaming.
    if (anyof(["live broadcast", "live sports", "live concert", "live news", "nonstop live", "continuous live", "ongoing live", "live program"]) and
        anyof(["audience", "viewers", "subscribers", "remote viewers", "broadcast", "distributed audience", "watchers"])):
        return "video_streaming"

    # Prose/corpus normalization and tokenization is text processing.
    if (anyof(["prose", "corpus", "text corpus", "written material", "written text", "sentences", "plain text", "text collection"]) and
        anyof(["normalize", "normalise", "tokenize", "tokenise", "strip unwanted characters", "clean", "split into tokens", "lemmatize", "stemming"]) and
        not anyof(["image", "photo", "picture", "camera", "video", "scan", "scanned"])):
        return "text_processing"

    # Explicit storage-footprint reduction is compression, regardless of archive/media wording.
    if anyof(["consume less disk space", "consume less storage", "take up less disk space", "occupy less disk space", "occupy less storage", "use less disk space", "use less storage", "reduce disk footprint", "lower disk footprint", "reduce storage footprint", "smaller storage footprint", "small storage footprint", "smaller archive"]):
        return "compression"

    # Camera/security footage + detection + persistence/retrieval is the camera->database pipeline.
    if (anyof(["camera", "camera feed", "camera imagery", "camera pictures", "security camera", "security-camera", "security footage", "security video", "security imagery", "surveillance", "surveillance footage", "surveillance frames", "monitoring imagery"]) and
        anyof(["detect", "detection", "detected", "identify", "find", "locate", "incident", "incidents", "event", "events", "sighting", "sightings"]) and
        anyof(["database", "data store", "save each detection", "save the detection", "save detections", "log the detections", "detection record", "detection records", "as a record", "as records", "persist", "persist each event", "looked up later", "lookup later", "subsequent lookup", "subsequent retrieval", "later retrieval", "database lookup", "database retrieval", "later queries", "future queries", "persistent storage"])):
        return "camera_to_database_pipeline"

    # Compression: explicit size/footprint reduction should outrank archive/storage pipelines.
    if (anyof(["compress", "compression", "compressed", "shrink", "make smaller", "take up less disk space", "lower the disk footprint", "reduce disk footprint", "disk footprint", "reduce file size", "reduce storage size", "reduce storage footprint", "lower storage footprint", "use less disk space", "take up less space", "occupy less storage", "occupies less storage", "use less storage", "less storage", "compact", "smaller archive", "smaller representation"]) and
        anyof(["file", "files", "archive", "archives", "backup", "backups", "data", "dataset", "payload", "document", "documents", "video archive", "storage", "disk space"])):
        return "compression"

    # 1) Multimodal must beat speech/audio single-modality tasks.
    if allof(
        ["image", "photo", "picture", "visual"],
        ["speech", "spoken", "voice", "audio"],
        ["text", "typed", "written", "prompt", "instructions", "context"],
        ["together", "jointly", "combine", "combined", "fuse", "fusion", "same workflow", "single workflow", "multimodal", "multi-modal"],
    ): return "multimodal_ai_pipeline"

    # Explicit camera/sensor -> database pipelines must outrank their single-task child.
    if (anyof(["camera", "camera feed", "camera frames", "camera images", "video feed", "incoming camera imagery", "camera imagery"]) and
        anyof(["detect", "detection", "detected", "locate", "identify", "find", "spot", "annotate", "inspect", "incident", "incidents", "event", "events", "sightings"]) and
        anyof(["database", "data store", "persistent storage", "durable storage", "save the detection", "save detections", "save those detections", "record the detection", "persist the detection", "record the sightings", "store the sightings", "save the sightings", "log the sightings", "detection records", "detections as records", "log the detections", "record the detections", "records for subsequent lookup", "subsequent lookup", "records for future queries", "future queries", "database retrieval", "later retrieval", "later queries", "query later", "for later queries", "stored for later"])):
        return "camera_to_database_pipeline"
    if (anyof(["sensor", "telemetry", "device measurements", "field measurements", "sensor readings"]) and
        anyof(["aggregate", "aggregation", "combine", "roll up", "summarize", "summary"]) and
        anyof(["database", "data store", "persistent storage", "durable storage", "persist", "save"])):
        return "sensor_to_database_pipeline"

    # Generic video processing: frame extraction + frame-level transformation, distinct from transcoding.
    if (anyof(["video", "movie", "recording", "footage", "clip"]) and
        anyof(["frame", "frames", "extract frames", "selected frames", "frame by frame", "sample frames"]) and
        anyof(["transform", "transformation", "filter", "process", "modify", "operation", "visual operation"]) and
        not anyof(["codec", "codecs", "encode", "encoding", "re-encode", "transcode", "resolution variant", "bitrate"])):
        return "video_processing"

    # Video transcoding: source video/movie + codec/encoding/resolution variants.
    if (anyof(["video", "movie", "recording", "source movie", "source video", "media file"]) and
        anyof(["codec", "codecs", "encoded", "encoding", "re-encode", "reencode", "transcode", "transcoding", "resolution", "resolutions", "variant", "variants"]) and
        anyof(["generate", "produce", "create", "convert", "output", "versions", "variants"])):
        return "video_transcoding"

    # 2) Live delivery/viewing is streaming, not frame processing or detection.
    if anyof(["live feed", "live stream", "real-time feed", "realtime feed", "live broadcast", "live event feed", "continuous live"]) and anyof(["viewers", "audience", "watching", "broadcast", "deliver", "distribute", "playback", "remote"]):
        return "video_streaming"

    # 3) OCR: photographed/printed material -> text.
    if anyof(["ocr", "optical character"]): return "ocr"
    if allof(
        ["scan", "scanned", "photographed", "photograph", "receipt", "invoice", "label", "manifest", "paperwork", "document photo", "shipping form"],
        ["read", "reading", "extract", "recognize", "digitize", "digitise", "capture", "convert", "turn"],
        ["text", "wording", "words", "characters", "printed", "writing"],
    ): return "ocr"

    # 3b) Plain-text normalization/tokenization belongs to text processing.
    if (anyof(["plain text", "text collection", "text corpus", "documents", "sentences", "words", "tokens", "text records"]) and
        anyof(["normalize", "normalise", "tokenize", "tokenise", "stemming", "lemmatize", "lemmatisation", "clean text", "split into tokens", "prepare text"]) and
        not anyof(["image", "images", "photo", "photos", "picture", "pictures", "camera", "video"])):
        return "text_processing"

    # Snapshot/frame box localization is object detection even when the prompt omits the word image.
    if (anyof(["snapshot", "snapshots", "still", "stills", "frame", "frames", "photo", "photograph", "picture", "camera", "footage"]) and
        anyof(["draw boxes", "put boxes", "bounding boxes", "box around", "boxes around", "place boxes", "mark the positions", "locate"]) and
        anyof(["vehicle", "vehicles", "truck", "trucks", "staff", "staff member", "staff members", "worker", "workers", "employee", "employees", "forklift", "forklifts", "shopper", "shoppers", "cart", "carts", "shelf", "shelves", "person", "people", "pedestrian", "objects"])):
        return "object_detection"

    # 4) Object detection: visual input + localization + entity.
    if allof(
        ["image", "images", "photo", "photos", "picture", "pictures", "frame", "frames", "camera", "footage", "video"],
        ["detect", "detection", "locate", "mark", "spot", "find", "identify", "annotate", "draw boxes", "bounding boxes", "place boxes"],
        ["object", "objects", "people", "persons", "pedestrians", "cars", "vehicles", "trucks", "buses", "motorcycles", "bicycles", "workers", "forklifts", "signs", "targets"],
    ) and not anyof(["pixel mask", "pixel masks", "per-pixel", "segmentation", "semantic segmentation", "instance segmentation"]):
        return "object_detection"

    # Audio classification: classify environmental/acoustic clips into sound categories, not transcription.
    if (anyof(["microphone clip", "microphone clips", "audio clip", "audio clips", "sound clip", "sound clips", "recording", "recordings", "acoustic recording", "acoustic recordings"]) and
        anyof(["decide whether", "decide which", "identify which", "determine whether", "assign", "categorize", "categorise", "classify", "which category", "which sound", "what sound", "type of sound"]) and
        anyof(["rain", "traffic", "machinery", "engine", "siren", "bird", "dog", "alarm", "environmental sound", "sound category", "acoustic event"]) and
        not anyof(["transcript", "transcribe", "transcription", "spoken words", "speech to text", "convert speech", "convert audio to text"])):
        return "audio_classification"

    # 5) Image processing: manipulation/enhancement without a label/detection goal.
    if allof(
        ["image", "images", "photo", "photos", "picture", "pictures", "photograph", "photographs"],
        ["thumbnail", "thumbnails", "preview", "previews", "sharpen", "sharpening", "brightness", "contrast", "resize", "resizing", "crop", "cropping", "blur", "blurring", "rotate", "rotation", "enhance", "enhancement", "color correction", "preprocess", "pre-processing"],
    ) and not anyof(["classify", "classification", "categorize", "category", "categories", "detect objects", "object detection", "segment", "segmentation", "pixel mask"]):
        return "image_processing"

    # 6) API-cache-database composite must beat its single-task components.
    if allof(["api", "http", "http endpoint", "http request", "http requests", "endpoint", "rest api", "rest service", "rest endpoint", "rest requests"], ["cache", "cached", "in-memory", "in memory", "memory cache", "redis"], ["database", "sql", "sql database", "sql backing store", "relational database", "persistent database", "backing database", "backing store", "data store"]):
        return "api_cache_database_pipeline"

    # Residency + duplicate-request avoidance is a strong cache signature even without the word cache.
    if (anyof(["resident", "resident in memory", "resident in ram", "in memory", "memory-resident", "ram"]) and
        anyof(["frequently requested", "repeated requests", "repeat requests", "later identical requests", "identical requests", "same requests", "repeated reads"]) and
        anyof(["origin", "origin service", "backend", "underlying service", "without contacting", "do not have to hit"])):
        return "cache"

    # Strong implicit cache semantics: residency + repeat/bypass behavior.
    if (anyof(["in memory", "resident in memory", "memory-resident", "ram", "resident in ram"]) and
        anyof(["repeated requests", "repeat requests", "repeated reads", "repeat reads", "bypass the backend", "bypass the underlying service", "skip the backend", "avoid the backend", "without contacting the backend", "avoid the origin service", "underlying service"]) and
        anyof(["query", "queries", "lookup", "lookups", "answer", "answers", "result", "results", "response", "responses", "key", "keys"])):
        return "cache"

    # 7) Cache implicit wording.
    if allof(["hot keys", "hot values", "frequently reused", "frequently accessed", "recently used", "recently accessed", "recent lookup results", "repeated lookups", "repeated reads", "popular keys", "keep in memory", "keep in ram", "memory-resident"], ["lookup", "lookups", "retrieve", "read", "reads", "serve", "answer", "avoid repeated trips"]):
        return "cache"

    # 8) Recommendation: person + history/preference + rank/select/order.
    if allof(
        ["customer", "customers", "user", "users", "shopper", "shoppers", "consumer", "consumers", "subscriber", "subscribers", "listener", "listeners", "account", "accounts", "profile", "profiles"],
        ["purchase history", "past purchases", "previous purchases", "buying history", "buying activity", "browsing history", "browsing activity", "prior activity", "previous activity", "earlier activity", "behavior", "behaviour", "earlier behavior", "previous behavior", "past behavior", "listening behavior", "listening habits", "listening history", "past listening", "previous listening", "past choices", "previous choices", "earlier choices", "previous selections", "past selections", "earlier selections", "choice history", "ratings", "preferences", "interests", "tastes", "history"],
        ["recommend", "recommendation", "suggest", "select", "choose", "decide which", "determine which", "decide", "rank", "ranking", "prioritize", "surface", "personalize", "personalized", "put the best", "put the most suitable", "place the most suitable", "order", "ordering", "sort", "sorting", "arrange", "arranging", "organize", "organizing", "order the choices", "order the options"],
        ["product", "products", "item", "items", "catalog", "merchandise", "listing", "listings", "offer", "offers", "option", "options", "choice", "choices", "content", "songs", "movies"],
    ): return "recommendation"

    # 9) Time-series: temporal sequence + future objective, before sensor aggregation.
    if allof(["hourly", "half-hour", "half-hourly", "daily", "weekly", "monthly", "timestamped", "time-stamped", "chronological", "time series", "sequence of readings", "sequence of measurements", "ordered sequence", "historical demand", "past demand", "demand history"], ["forecast", "forecasting", "predict", "prediction", "estimate", "project", "future", "next hour", "next day", "next week", "tomorrow", "following day", "upcoming", "expected values", "future demand"] ) and not anyof(["anomaly", "outlier", "fault", "baseline", "deviation from normal"]):
        return "time_series_forecasting"

    # 10) Graph before engineering/matrix fallbacks.
    if allof(["graph", "graphs", "vertices", "vertex", "edges", "edge", "links", "nodes", "adjacency list", "adjacency matrix"], ["traverse", "traversal", "reachability", "find paths", "compute paths", "shortest path", "connectivity", "centrality", "pagerank", "path search", "path calculation"]):
        return "graph_processing"

    # Explicit frequency-domain transform/spectrum computation should resolve to FFT before generic signal processing.
    if (anyof(["frequency spectrum", "frequency-domain", "frequency domain", "spectral coefficients", "spectral components", "spectrum of", "frequency components"]) and
        anyof(["sampled", "samples", "sampled measurements", "sampled voltage", "time domain", "time-domain", "signal samples"]) and
        anyof(["transform", "compute", "calculate", "convert", "coefficients", "spectrum"])):
        return "fft"

    # Log processing: textual log stream + parsing/counting/aggregation.
    if (anyof(["log", "logs", "log lines", "log entries", "event logs", "application logs", "system logs"]) and
        anyof(["parse", "parsed", "parsing", "ingest", "read", "analyze", "aggregate", "aggregate counts", "count", "counts", "tally", "summarize"]) and
        anyof(["error", "errors", "failure", "failures", "warning", "warnings", "fault", "faults", "events", "messages", "entries"])):
        return "log_processing"

    # General signal processing: sampled waveform/sensor/acoustic context + signal operation.
    if (anyof(["signal", "waveform", "waveforms", "vibration", "vibration data", "gyroscope", "accelerometer", "sampled data", "sampled measurements", "acoustic signal", "microphone signal", "audio waveform"]) and
        anyof(["filter", "filtering", "denoise", "denoising", "remove noise", "smooth", "resample", "wavelet", "derive descriptors", "calculate descriptors", "derive features", "signal features", "feature extraction", "analyze the signal"])):
        return "signal_processing"

    # 11) Numerical optimization before engineering.
    if allof(["optimize", "optimization", "minimize", "minimizes", "maximize", "optimal", "optimum", "lowest objective", "smallest objective", "best feasible"], ["parameter", "parameters", "parameter values", "variables", "design variables", "objective", "objective function", "cost function", "feasible", "constraint", "constraints", "bounds"]):
        return "numerical_optimization"

    # 12) ETL before sensor/database composites.
    if allof(["source records", "source rows", "source tables", "source files", "raw records", "raw data", "raw exports", "input records", "incoming records", "source dataset", "csv records"], ["clean", "cleaning", "normalize", "standardize", "harmonize", "reshape", "transform", "transformation", "join", "merge", "derive columns", "derived columns", "enrich"], ["reporting table", "reporting store", "analytics table", "analytical table", "warehouse", "data warehouse", "data lake", "destination table", "output table", "data store", "populate", "load the result", "write the result"]):
        return "etl_data_processing"

    # 13) Generic model inference before engineering.
    if allof(["trained model", "trained predictive model", "pretrained model", "predictive model", "fitted model", "fitted prediction model", "prediction model", "regression model", "classifier model", "trained network"], ["apply", "run", "execute", "serve", "score", "predict", "generate predictions", "make predictions", "perform inference", "infer"], ["feature vector", "feature vectors", "feature row", "feature rows", "feature record", "feature records", "new sample", "new samples", "incoming feature", "incoming features", "new input", "new inputs", "fresh features", "incoming data"]):
        return "model_inference"

    # 14) Scientific/engineering calculation.
    if allof(["mechanical part", "mechanical component", "machine part", "assembly", "component", "structure", "structural", "stress", "stresses", "strain", "deflection", "deformation", "displacement", "force", "forces", "load case", "load cases", "applied load", "applied loads", "temperature", "thermal", "pressure", "finite element", "finite-element", "fea", "material properties"], ["calculate", "compute", "evaluate", "compare", "analyze", "analysis", "solve", "determine", "assess"]):
        return "scientific_engineering_workloads"

    # 15) Compression before file service.
    if allof(["compress", "compression", "compressed", "shrink", "make smaller", "reduce file size", "reduce storage size", "reduce transfer size", "pack", "compact", "smaller representation", "less space"], ["file", "files", "archive", "archives", "backup", "backups", "data", "dataset", "payload", "document", "documents", "storage"]):
        return "compression"

    # 16) Shared file service before summarization/text fallbacks.
    if allof(["shared files", "shared documents", "remote files", "remote documents", "network folder", "shared folder", "file access"], ["read", "write", "read and write", "access", "clients", "remote users", "multiple users", "network clients"]):
        return "file_service"
    return None

class Model1Hybrid:
    """
    Hybrid Model 1:
      natural language -> semantic workload extraction -> deterministic
      constrained cluster planner -> load-balancer-ready output.

    The ML component learns task/preference/burst classification using
    linear logistic-loss classifiers over a shared word+character TF-IDF space.
    Exact numeric quantities are preferentially extracted from the text,
    because 1200 requests/sec should remain 1200 rather than be regressed
    to an approximate value.
    """

    NODE_TYPES = [
        "pi1bplus_512_eth", "pi2b_1_eth", "pi_zero2w_512_wifi",
        "pi3bplus_1_eth",
        "pi4b_1_eth", "pi4b_2_eth", "pi4b_4_eth", "pi4b_8_eth",
        "pi5_2_eth", "pi5_4_eth", "pi5_8_eth", "pi5_16_eth"
    ]

    def __init__(self):
        self.vectorizer = FeatureUnion([
            ("word", TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=1,
                                     sublinear_tf=True, max_features=5000)),
            ("char", TfidfVectorizer(analyzer="char_wb", lowercase=True, ngram_range=(3,5),
                                     min_df=1, sublinear_tf=True, max_features=7000))
        ])
        self.task_model=None
        self.burst_model=None
        self.preference_model=None
        self.hardware={}
        self.version="rpi-cluster-model1-hybrid-v2.48-composite-precedence-r52"

    def fit(self, records):
        if not records:
            raise ValueError("No training records.")
        X=self.vectorizer.fit_transform([canonicalize(r["user_request"]) for r in records])
        # v2.5 uses SGDClassifier with logistic loss. This preserves the
        # linear logistic-loss decision function of the v2.4 classifiers while
        # making training tractable for the expanded 44-class sparse feature set.
        self.task_model=SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=3,
                                      tol=None, random_state=20261001, average=False).fit(
            X,[r["input_spec"]["task"] for r in records])
        self.burst_model=SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=2,
                                       tol=None, random_state=20261002, average=False).fit(
            X,[r["input_spec"]["is_bursty"] for r in records])
        self.preference_model=SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=2,
                                            tol=None, random_state=20261003, average=False).fit(
            X,[r["input_spec"]["deployment_preference"] for r in records])
        return self

    def _ml_classify(self, text):
        X=self.vectorizer.transform([canonicalize(text)])
        return (
            str(self.task_model.predict(X)[0]),
            int(self.burst_model.predict(X)[0]),
            str(self.preference_model.predict(X)[0])
        )

    def _task_confidence(self, text, final_task):
        """Margin between the top two ML task scores. Informational only: it never
        changes the task. A small margin, or a rule/ML disagreement, sets low_confidence."""
        try:
            X=self.vectorizer.transform([canonicalize(text)])
            d=self.task_model.decision_function(X)[0]
            order=sorted(range(len(d)), key=lambda i:-d[i])
            top,second=order[0],order[1]
            margin=float(d[top]-d[second])
            ml_top=str(self.task_model.classes_[top])
            return {"ml_top":ml_top,"runner_up":str(self.task_model.classes_[second]),
                    "margin":round(margin,3),
                    "rule_overrode_ml":ml_top!=final_task,
                    "low_confidence":bool(margin<LOW_CONF_MARGIN or ml_top!=final_task)}
        except Exception:
            return {"low_confidence":False}

    @staticmethod
    def _extract_rate(text):
        t=text.lower().replace(",","")
        num=r"(\d+(?:\.\d+)?(?:[kmg])?)"
        marker=r"(?:per\s*second|each\s*second|a\s*second|every\s+second|/s|rps)"

        # Multi-feed frame-rate form: "8 camera feeds ... 15 frames per second per feed".
        m=re.search(num+r"\s+(?:live\s+)?(?:camera|video|stream)(?:\s+(?:feeds?|streams?))?[^0-9]{0,90}"+num+r"\s+(?:frames?|fps)[^0-9]{0,35}(?:per\s+(?:feed|stream))?",t)
        if m:
            # Only accept it as a rate when the frame number itself has a rate marker,
            # or the phrase explicitly says per feed/stream.
            tail=t[m.start(2):m.end(2)+60]
            if re.search(marker,tail) or re.search(r"per\s+(?:feed|stream)",tail):
                return number_value(m.group(1))*number_value(m.group(2))

        # N devices/sensors, each sending M messages/events per second.
        m=re.search(num+r"\s+(?:devices?|sensors?)[^0-9]{0,90}"+num+r"\s+(?:messages?|events?)[^0-9]{0,25}"+marker,t)
        if m:
            return number_value(m.group(1))*number_value(m.group(2))

        # N devices, each sending one/M message/event every S seconds.
        m=re.search(num+r"\s+(?:devices?|sensors?)[^0-9]{0,100}each\s+sending\s+(one|"+num+r")\s+(?:message|event)s?[^0-9]{0,35}every\s+(?:(one|"+num+r")\s*)?seconds?",t)
        if m:
            interval=number_value(m.group(3)) if m.group(3) else 1.0
            return number_value(m.group(1))*number_value(m.group(2))/interval

        units=(r"requests?|reqs?|calls?|queries?|qps|messages?|events?|jobs?|tasks?|images?|frames?|"
               r"work\s*units?|chunks?|segments?|clips?|documents?|pages?|files?|records?|items?|"
               r"observations?|samples?|packets?|lookups?|operations?|updates?|invocations?|hits?|"
               r"predictions?|measurements?|readings?|check-ins?|publications?|assets?|entries?")
        words=r"(?:[a-z][a-z0-9/-]*\s+){0,6}"
        # Explicit known-unit rate.
        m=re.search(num+r"\s*"+words+r"(?:"+units+r")\s*"+marker,t)
        if m:
            return number_value(m.group(1))

        # Last-resort rate form for unfamiliar units, e.g. "180 measurements every second".
        # The phrase is tightly bounded to prevent pathological regex backtracking.
        m=re.search(num+r"\s+(?:[a-z][a-z0-9/-]*\s+){0,6}"+marker,t)
        if m:
            return number_value(m.group(1))

        # "around 1.8k rps/qps".
        m=re.search(r"(?:around|about|roughly|approximately|close to)\s*"+num+r"\s*(?:rps|qps)",t)
        if m:
            return number_value(m.group(1))
        return None

    @staticmethod
    def _extract_payload(text):
        t=text.lower().replace(",","")
        m=re.search(r"(\d+(?:\.\d+)?)\s*(kb|mb|gb)\s*(?:per\s*(?:request|query|job|task|image|event)|payload|each)",t)
        if not m:
            m=re.search(r"(?:payload|input|request|object|image|transfer)[^.;]{0,40}?(\d+(?:\.\d+)?)\s*(kb|mb|gb)",t)
        if not m:
            return None
        value=float(m.group(1)); unit=m.group(2)
        return value if unit=="kb" else value*1024 if unit=="mb" else value*1024*1024

    @staticmethod
    def _extract_memory(text):
        t=text.lower()
        m=re.search(r"(\d+(?:\.\d+)?)\s*(mb|gb)\s*(?:working\s*)?(?:memory|ram)\s*(?:per\s*(?:request|query|job|task))?",t)
        if not m:
            m=re.search(r"(\d+(?:\.\d+)?)\s*(mb|gb)\s*(?:per\s*(?:request|query|job|task))",t)
        if not m:
            return None
        v=float(m.group(1)); return v if m.group(2)=="mb" else v*1024

    @staticmethod
    def _extract_latency(text):
        t=text.lower()
        m=re.search(r"(?:under|below|within|target(?:\s*latency)?\s*of|latency(?:\s*target)?\s*(?:is|of)?)\s*(\d+(?:\.\d+)?)\s*(ms|s)\b",t)
        if not m:
            return None
        v=float(m.group(1)); return v if m.group(2)=="ms" else v*1000

    @staticmethod
    def _extract_parallelism(text):
        t=text.lower()
        for pat in [
            r"(\d+(?:\.\d+)?)\s*(?:live\s+)?(?:camera\s*)?streams?",
            r"(\d+(?:\.\d+)?)\s*(?:live\s+)?(?:camera\s*)?feeds?",
            r"(\d+(?:\.\d+)?)\s*concurrent",
            r"(\d+(?:\.\d+)?)\s*replicas?"
        ]:
            m=re.search(pat,t)
            if m: return int(round(float(m.group(1))))
        return None

    @staticmethod
    def _extract_burst_factor(text, is_bursty):
        t=text.lower()
        m=re.search(r"(\d+(?:\.\d+)?)\s*x\b.{0,20}(?:spike|surge|peak|burst)",t)
        if m: return max(1.0,float(m.group(1)))
        return 1.5 if is_bursty else 1.0

    def _task_from_keywords(self, text, ml_task):
        """Resolve task intent with high-specificity semantic boundaries.

        v2.6 strengthens open-ended prompt handling around the 44-task ontology.
        The resolver distinguishes an operation's *intent* from incidental words
        such as "camera", "transcript", "signal", or "rank".  Specific child
        tasks win over generic parents, while composites require explicit storage
        / pipeline semantics.
        """
        priority_task = _priority_semantic_gate(text)
        if priority_task is not None:
            return priority_task

        t = re.sub(r"\s+", " ", text.lower()).strip()

        def has_any(items):
            return any(x in t for x in items)

        def has_all(*groups):
            return all(has_any(g) for g in groups)

        def regex(pattern):
            return re.search(pattern, t) is not None

        # ================================================================
        # TOP-PRIORITY SEMANTIC PREFLIGHT
        # ================================================================
        # These gates run before ALL legacy class/composite fallbacks. They are
        # deliberately structural: source modality + operation/objective + target.
        # This prevents incidental nouns (file, model, database, frequency, camera,
        # etc.) from hijacking a clearly stated workload.

        # OCR: visual text extraction.
        if has_any(["ocr", "optical character"]):
            return "ocr"
        if (has_any(["scan", "scanned", "photographed", "photograph", "photo of", "receipt", "invoice", "label", "labels", "shipping label", "shipping labels", "paper document", "page image", "document photo"])
                and has_any(["read", "reading", "extract", "recognize", "recognition", "convert to text", "turn it into text", "make it machine-readable", "make it searchable"])
                and has_any(["text", "wording", "words", "characters", "printed content", "writing"])):
            return "ocr"

        # Image processing: image manipulation/transformation, not classification.
        if (has_any(["image", "images", "photo", "photos", "picture", "pictures", "photograph", "photographs"])
                and has_any(["thumbnail", "thumbnails", "preview", "previews", "sharpen", "sharpening", "brightness", "contrast", "resize", "resizing", "crop", "cropping", "blur", "blurring", "rotate", "rotation", "enhance", "enhancement", "color correction", "preprocess", "pre-processing"])
                and not has_any(["classify", "classification", "categorize", "category", "categories", "detect objects", "object detection", "segment", "segmentation", "pixel mask", "pixel masks"])):
            return "image_processing"

        # API -> cache -> durable database composite. This must precede web_api, cache,
        # and database single-task fallbacks.
        if (has_any(["api", "http", "http service", "http endpoint", "endpoint", "rest service", "rest api"])
                and has_any(["cache", "cached", "in-memory", "in memory", "hot cache", "memory cache", "redis"])
                and has_any(["database", "durable database", "persistent database", "sql store", "relational store", "data store"])):
            return "api_cache_database_pipeline"

        # Recommendation: person/account + historical or preference context + selection/ranking.
        recommendation_person = has_any([
            "customer", "customers", "user", "users", "shopper", "shoppers", "consumer", "consumers",
            "account", "accounts", "profile", "profiles", "reader", "readers", "viewer", "viewers",
            "subscriber", "subscribers", "for each account", "for every account", "for each shopper", "for every shopper"
        ])
        recommendation_history = has_any([
            "purchase history", "past purchases", "previous purchases", "buying history", "buying activity",
            "browsing history", "browsing activity", "previous browsing", "prior browsing", "click history",
            "past behavior", "previous behavior", "prior activity", "earlier activity", "ratings", "preferences",
            "interests", "tastes", "what they bought", "what they viewed", "what they liked", "user history",
            "customer history", "account history"
        ])
        recommendation_action = has_any([
            "recommend", "recommendation", "suggest", "select", "choose", "rank", "ranking", "prioritize",
            "surface", "personalize", "personalized", "put the best", "show the best", "present the best",
            "place the most suitable", "return the most suitable", "order the choices", "order the options",
            "match each", "find the best matches"
        ])
        recommendation_target = has_any([
            "product", "products", "item", "items", "catalog", "catalog item", "catalog items", "catalog choice",
            "catalog choices", "catalog entry", "catalog entries", "merchandise", "listing", "listings",
            "offer", "offers", "option", "options", "choice", "choices", "content", "articles", "movies", "songs"
        ])
        if recommendation_person and recommendation_history and recommendation_action and (recommendation_target or has_any(["for each", "for every"])):
            return "recommendation"

        # Time-series forecasting: regular temporal sequence/history + future objective.
        temporal_source = has_any([
            "hourly", "half-hour", "half-hourly", "daily", "weekly", "monthly", "minute-by-minute",
            "timestamped", "time-stamped", "chronological", "time series", "sequence of readings",
            "sequence of measurements", "series of measurements", "historical demand", "past demand",
            "demand history", "historical consumption", "past consumption", "consumption history",
            "power usage history", "preceding measurements", "preceding readings", "measurements collected over time"
        ])
        temporal_objective = has_any([
            "forecast", "forecasting", "predict", "prediction", "estimate", "project", "project forward",
            "future", "next hour", "next day", "next week", "tomorrow", "following day", "upcoming",
            "expected values", "expected demand", "future demand", "future values"
        ])
        if temporal_source and temporal_objective and not has_any(["anomaly", "outlier", "fault", "deviation from normal", "baseline"]):
            return "time_series_forecasting"

        # Graph processing: graph topology + traversal/connectivity/path computation.
        graph_context = has_any([
            "graph", "graphs", "vertices", "vertex", "edges", "edge", "links", "nodes", "network topology",
            "adjacency list", "adjacency matrix", "connected components"
        ])
        graph_operation = has_any([
            "traverse", "traversal", "find paths", "compute paths", "shortest path", "connectivity",
            "centrality", "pagerank", "walk the graph", "graph algorithms", "graph computation",
            "path calculation", "network relationships"
        ])
        if graph_context and graph_operation:
            return "graph_processing"

        # Engineering/scientific workload: physical component/system terms + calculation/evaluation.
        engineering_context = has_any([
            "mechanical part", "mechanical component", "component", "machine part", "assembly", "structure",
            "structural", "beam", "truss", "bridge", "stress", "stresses", "strain", "strains",
            "deflection", "deflections", "deformation", "deformations", "displacement", "force", "forces",
            "load case", "load cases", "applied load", "applied loads", "temperature", "thermal",
            "pressure", "finite element", "finite-element", "fea", "material properties", "mechanical design"
        ])
        engineering_action = has_any([
            "calculate", "compute", "evaluate", "compare", "analyze", "analysis", "solve", "determine", "assess"
        ])
        if engineering_context and engineering_action:
            return "scientific_engineering_workloads"

        # Compression: explicit size-reduction operation on files/data/archives.
        compression_action = has_any([
            "compression", "compress", "shrink", "make smaller", "make the files smaller", "reduce file size",
            "reduce the file size", "reduce storage size", "reduce transfer size", "pack more tightly",
            "compact the files", "compact files", "smaller representation", "smaller archive"
        ])
        compression_target = has_any(["file", "files", "archive", "archives", "backup", "backups", "data", "dataset", "payload", "documents"])
        if compression_action and compression_target:
            return "compression"

        # --- High-confidence structural intent gates ---
        # Use source/objective/output structure so natural paraphrases do not depend
        # on one exact verb such as "route" or one exact noun such as "messages".
        text_source_struct = has_any([
            "email", "emails", "correspondence", "message", "messages", "support message", "support messages",
            "ticket", "tickets", "request", "requests", "support request", "support requests", "help request",
            "help requests", "chat", "chat message", "chat messages", "complaint", "complaints",
            "inquiry", "inquiries", "customer note", "customer notes", "case note", "help-center notes", "help center notes", "help-center note", "help center note", "notes"
        ])
        routing_target_struct = has_any([
            "queue", "queues", "bucket", "buckets", "category", "categories", "issue type", "issue types",
            "department", "departments", "team", "teams", "intent", "destination", "payment", "payments",
            "billing", "refund", "shipping", "delivery", "account", "login", "technical"
        ])
        routing_action_struct = has_any([
            "route", "sort", "assign", "direct", "place", "triage", "map", "classify", "categorize",
            "label", "file", "bucket", "organize", "organise", "send", "dispatch", "forward", "hand",
            "hand each", "hand off", "put", "group"
        ])
        if text_source_struct and routing_target_struct and routing_action_struct and not has_any(["transcribe", "transcription", "speech-to-text", "audio transcription"]):
            return "nlp_classification"
        # Even without an explicit routing verb, an input source + bucket/category
        # destination is sufficient when the task clearly describes textual triage.
        if text_source_struct and has_any(["bucket", "buckets", "category", "categories", "issue type", "issue types"]) and not has_any(["audio", "video", "image", "database", "api", "http"]):
            return "nlp_classification"

        written_source_struct = has_any([
            "report", "reports", "incident report", "incident reports", "narrative", "narratives", "case note",
            "case notes", "case record", "case records", "case file", "case files", "record", "records",
            "document", "documents", "write-up", "writeup", "write-ups", "research paper", "research papers",
            "research notes", "research write-ups", "research writeups", "meeting notes", "meeting material", "meeting transcript", "investigation",
            "investigation records", "written material", "written findings", "findings", "postmortem", "postmortems",
            "audit report", "audit reports"
        ])
        summary_output_struct = has_any([
            "brief", "briefs", "briefing", "briefing note", "briefing notes", "digest", "summary", "summaries",
            "main points", "key points", "key findings", "main findings", "important conclusions", "conclusions",
            "essential conclusions", "decisions", "action items", "follow-up actions", "follow up actions",
            "follow-ups", "follow ups", "next steps", "action list", "management notes", "management updates", "note", "notes", "executive note", "executive notes", "essential findings", "focused note", "short note",
            "one-paragraph", "one-page", "one page", "concise", "compact notes", "compact digest"
        ])
        shortening_struct = has_any([
            "summarize", "summarise", "condense", "shorten", "shrink", "reduce", "boil down", "boil",
            "compress", "turn", "convert", "produce", "create", "make", "distill", "abridge"
        ])
        if written_source_struct and summary_output_struct and shortening_struct:
            return "summarization"
        # An explicit summary-form output is itself sufficient to establish the
        # workload when the source is clearly long-form written material.
        if written_source_struct and summary_output_struct:
            return "summarization"

        signal_context_struct = has_any([
            "signal", "signals", "waveform", "waveforms", "vibration", "vibration trace", "vibration traces",
            "gyroscope", "gyroscope trace", "gyroscope traces", "accelerometer", "sensor waveform", "sensor waveforms",
            "sensor trace", "sensor traces", "sensor measurement", "sensor measurements", "sampled data",
            "sampled signal", "sampled signals", "sampled sensor", "sampled sensor traces", "microphone",
            "microphone signal", "microphone signals", "microphone measurement", "microphone measurements",
            "acoustic", "acoustic signal", "acoustic signals", "acoustic waveform", "acoustic waveforms",
            "acoustic trace", "acoustic traces", "recording", "recordings", "time-domain", "time domain"
        ])
        signal_operation_struct = has_any([
            "filter", "filtering", "denoise", "denoising", "remove noise", "remove interference", "noise reduction",
            "smooth", "smoothing", "resample", "resampling", "wavelet", "spectral", "spectrum", "frequency content",
            "frequency-domain", "frequency domain", "frequency-related", "frequency related", "derive features",
            "extract features", "feature extraction", "calculate features", "compute features", "derive descriptors",
            "calculate descriptors", "signal descriptors", "waveform features", "spectral characteristics",
            "time-domain descriptors", "frequency-domain descriptors", "signal analysis"
        ])
        if signal_context_struct and signal_operation_struct:
            return "signal_processing"

        # --- High-confidence intent gates ---
        # These four repaired families get an early structural gate. The gate uses
        # co-occurring source/objective/output semantics instead of exact cue phrases,
        # and runs before every legacy class and composite fallback.
        text_input = has_any([
            "email", "emails", "message", "messages", "support message", "support messages",
            "ticket", "tickets", "request", "requests", "support request", "support requests",
            "help request", "help requests", "chat", "chat message", "chat messages",
            "complaint", "complaints", "inquiry", "inquiries", "service inquiry", "service inquiries",
            "correspondence", "customer correspondence", "case correspondence"
        ])
        routing_output = has_any([
            "queue", "queues", "bucket", "buckets", "category", "categories", "issue type",
            "issue types", "department", "departments", "team", "teams", "intent", "destination",
            "payment", "payments", "billing", "refund", "shipping", "delivery", "account", "login", "technical"
        ])
        routing_action = has_any([
            "route", "sort", "assign", "direct", "place", "triage", "map", "classify",
            "categorize", "label", "file", "bucket", "organize", "organise", "send", "dispatch"
        ])
        if text_input and routing_output and routing_action and not has_any(["transcribe", "transcription", "speech-to-text", "audio transcription"]):
            return "nlp_classification"
        if text_input and has_any(["bucket", "buckets", "category", "categories", "issue type", "issue types"]) and not has_any(["audio", "video", "image", "database", "api", "http"]):
            return "nlp_classification"

        written_source = has_any([
            "report", "reports", "incident report", "incident reports", "narrative", "narratives",
            "case note", "case notes", "case record", "case records", "record", "records",
            "document", "documents", "write-up", "writeups", "write-ups", "research paper", "research papers",
            "research notes", "meeting notes", "meeting material", "investigation", "investigation records",
            "written material", "written findings", "findings", "postmortem", "postmortems"
        ])
        summary_output = has_any([
            "brief", "briefs", "briefing", "briefing note", "briefing notes", "digest", "summary", "summaries",
            "main points", "key points", "key findings", "main findings", "important conclusions", "decisions",
            "action items", "follow-up actions", "follow up actions", "action list", "management notes", "management updates", "note", "notes", "executive note", "executive notes", "essential findings", "focused note", "short note",
            "one-paragraph", "one-page", "one page", "concise"
        ])
        shortening_action = has_any([
            "summarize", "summarise", "condense", "shorten", "shrink", "reduce", "boil down", "boil",
            "digest", "compress", "turn", "convert", "produce", "create", "make"
        ])
        if written_source and summary_output and shortening_action:
            return "summarization"

        signal_context = has_any([
            "signal", "signals", "waveform", "waveforms", "vibration", "vibration trace", "vibration traces",
            "accelerometer", "sensor waveform", "sensor waveforms", "sensor trace", "sensor traces",
            "sensor measurement", "sensor measurements", "sampled data", "sampled signal", "sampled signals",
            "sampled sensor", "sampled sensor traces", "microphone", "microphone signal", "microphone signals",
            "microphone measurement", "microphone measurements", "acoustic", "acoustic signal", "acoustic signals",
            "acoustic waveform", "acoustic waveforms", "acoustic trace", "acoustic traces", "time-domain", "time domain"
        ])
        signal_operation = has_any([
            "filter", "filtering", "denoise", "denoising", "remove noise", "remove interference", "noise reduction",
            "smooth", "smoothing", "resample", "resampling", "wavelet", "spectral", "spectrum", "frequency content",
            "frequency-domain", "frequency domain", "derive features", "extract features", "feature extraction",
            "calculate features", "compute features", "derive descriptors", "calculate descriptors", "frequency-related features", "frequency related features", "signal descriptors",
            "waveform features", "spectral characteristics", "time-domain descriptors", "frequency-domain descriptors"
        ])
        if signal_context and signal_operation:
            return "signal_processing"

        # --- High-specificity semantic preflight ---
        # These are deliberately evaluated before broad legacy/composite fallbacks.
        # They describe an explicit transformation/objective, so incidental nouns
        # such as "file", "database", "audio", or "frequency" cannot steal the task.

        # NLP/text classification: textual items are assigned to queues/buckets/
        # departments/intents.
        if (has_any(["email", "emails", "message", "messages", "support message", "support messages",
                     "ticket", "tickets", "request", "requests", "chat", "chats", "chat message",
                     "chat messages", "complaint", "complaints", "text inquiry", "text inquiries"])
                and has_any(["route", "sort", "assign", "direct", "place", "triage", "map", "classify",
                             "categorize", "category", "label", "file"])
                and has_any(["queue", "queues", "bucket", "buckets", "category", "categories", "department",
                             "departments", "team", "teams", "intent", "payment", "payments", "shipping",
                             "delivery", "billing", "account", "technical", "refund", "login"])
                and not has_any(["transcribe", "transcription", "speech-to-text", "audio transcription"])):
            return "nlp_classification"

        if (has_any(["request", "requests", "message", "messages", "support request", "service request", "service requests",
                     "ticket", "tickets", "email", "emails", "chat", "chat messages", "complaint", "complaints"])
                and has_any(["bucket", "buckets"])
                and has_any(["issue type", "issue types", "categories", "category", "queues", "queue", "teams", "departments", "intent"])
                and not has_any(["audio", "video", "image", "database", "api", "http"])):
            return "nlp_classification"

        # Summarization: long written material is explicitly shortened into a brief,
        # digest, summary, or briefing note.
        if (has_any(["report", "reports", "incident report", "incident reports", "narrative", "narratives",
                     "case notes", "case note", "document", "documents", "write-up", "writeup", "research paper",
                     "research papers", "meeting notes", "investigation records", "written material"])
                and has_any(["brief", "briefs", "briefing", "briefing note", "briefing notes", "digest", "summary",
                             "summaries", "one-paragraph", "one page", "one-page", "concise", "key findings",
                             "main findings", "main points", "important conclusions", "decisions", "follow-up actions", "follow up actions",
                             "action list", "action items"])
                and has_any(["reduce", "reduced", "shrink", "shorten", "condense", "turn", "convert", "produce",
                             "create", "make", "compress"])):
            return "summarization"

        # Cryptographic transformation: specific crypto mechanisms/objectives beat a
        # generic database/web/text workload even when the protected data is stored there.
        if (has_any(["aes", "aes-gcm", "aes-cbc", "symmetric cipher", "cipher", "ciphering", "cryptographic",
                     "cryptography", "encryption", "decrypt", "encrypted", "cryptographic operations",
                     "cryptographic transform", "cryptographic transforms"])
                and has_any(["protect", "secure", "encrypt", "decrypt", "cipher", "confidentiality", "transform",
                             "operation", "operations", "payload", "payloads", "data", "records", "messages", "application data",
                             "application records", "service data"])):
            return "encryption"

        # General signal processing: waveform/sample filtering, resampling, denoising,
        # spectral analysis, or signal-feature extraction. This must precede audio
        # classification and standalone FFT because those may be incidental steps.
        signal_ctx_preflight = has_any([
            "signal", "signals", "waveform", "waveforms", "vibration", "vibration trace", "vibration traces",
            "accelerometer", "sensor waveform", "sensor waveforms", "sensor trace", "sensor traces",
            "sampled data", "sampled signal", "sampled signals", "sampled sensor", "sampled sensor traces",
            "microphone signal", "microphone signals", "microphone measurement", "microphone measurements",
            "acoustic signal", "acoustic signals", "acoustic waveform", "acoustic waveforms", "acoustic trace",
            "acoustic traces", "sensor measurements", "sensor measurement", "time-domain measurements",
            "time-domain sensor measurements", "sampled measurements", "time-domain data"
        ])
        signal_op_preflight = has_any([
            "filter", "filtering", "denoise", "denoising", "remove noise", "noise reduction", "smooth", "resample",
            "resampling", "wavelet", "spectral analysis", "spectral characteristics", "frequency-domain",
            "frequency domain", "digital filtering", "derive features", "derive signal features", "extract features",
            "extract signal features", "compute features", "calculate signal features", "waveform features",
            "time-domain descriptors", "frequency-domain descriptors", "signal descriptors"
        ])
        if signal_ctx_preflight and signal_op_preflight:
            return "signal_processing"

        # Anomaly detection structural gate: measured signal/history + deviation-from-baseline
        # objective. This must outrank composite pipelines when words such as "camera",
        # "database", or "sensor" are merely contextual.
        anomaly_source = has_any([
            "historical measurements", "historical readings", "operating history", "historical pattern",
            "baseline", "normal operating pattern", "established pattern", "expected behavior",
            "vibration pattern", "motor pattern", "machine behavior", "motor telemetry", "fresh motor telemetry", "telemetry history", "sensor history", "operating baseline", "motor baseline"
        ])
        anomaly_deviation = has_any([
            "departure", "departures", "deviate", "deviation", "deviations", "unusual", "atypical",
            "abnormal", "outlier", "outliers", "anomaly", "anomalies", "fault", "faults",
            "looks different", "different from normal", "different than normal", "break from normal"
        ])
        anomaly_action = has_any([
            "detect", "flag", "identify", "spot", "find", "raise an alert", "raise an alarm",
            "alert", "warn", "notify"
        ])
        if anomaly_source and anomaly_deviation and anomaly_action:
            return "anomaly_detection"

        # ETL structural gate: raw records/data -> cleanup/transform/enrichment -> persisted
        # dataset. It must outrank sensor-to-database composites when "storage" is merely
        # the destination of a general data pipeline.
        etl_source = has_any([
            "raw transaction rows", "raw records", "raw data", "source records", "source rows",
            "incoming records", "transaction rows", "raw files", "log files", "source dataset",
            "source csv", "source csv records", "csv records", "raw csv", "source tables", "input tables",
            "data extract", "input dataset", "incoming table", "source table"
        ])
        etl_transform = has_any([
            "clean", "cleaned", "normalize", "normalized", "standardize", "transform", "transformed",
            "enrich", "enriched", "join", "merge", "filter fields", "reshape", "prepare the data"
        ])
        etl_persist = has_any([
            "load into", "write to", "write the cleaned dataset", "write the resulting table", "write the prepared table",
            "persist", "store", "storage", "warehouse", "data lake", "database", "data store", "destination table",
            "output dataset", "resulting table", "prepared table", "save the result"
        ])
        if etl_source and etl_transform and etl_persist:
            return "etl_data_processing"

        # --- Explicit multi-stage/composite workflows ---
        # Keep composites highest priority, but only when the pipeline really
        # contains the required source -> processing -> storage semantics.
        if (has_any(["camera", "visual feed", "video feed"])
                and has_any(["detect", "detection", "spot", "locate", "identify objects", "identify people", "identify vehicles"])
                and has_any(["database", "store", "save", "persist", "record results", "write results"])):
            return "camera_to_database_pipeline"
        if (has_any(["sensor", "telemetry", "field measurement", "iot"])
                and has_any(["database", "data store", "warehouse"])
                and has_any(["aggregate", "aggregation", "combine", "reduce", "summarize", "summarize readings", "roll up"])
                and has_any(["store", "save", "persist", "write", "insert", "load"])):
            return "sensor_to_database_pipeline"
        if (has_any(["sensor", "telemetry", "field measurement", "device telemetry"])
                and has_any(["combine", "aggregate", "summarize", "reduce"])
                and has_any(["store", "save", "persist", "write", "insert"])):
            return "sensor_to_database_pipeline"
        if (has_any(["api", "endpoint", "backend", "rest service"])
                and has_any(["cache", "cached", "redis", "hot lookup", "memory-resident"])
                and has_any(["database", "datastore", "data store", "persistent store", "durable store", "backing database"])):
            return "api_cache_database_pipeline"
        if ((has_any(["audio", "speech", "voice"])
             and has_any(["image", "picture", "photo", "video"])
             and has_any(["text", "prompt"])
             and has_any(["combine", "jointly", "together", "multiple modalities", "multimodal", "multi-modal"]))
                or has_any(["multimodal", "multi-modal", "multiple modalities"])):
            return "multimodal_ai_pipeline"
        if has_any(["message broker", "publish/subscribe", "pub/sub", "iot broker"]):
            return "mqtt"

        # --- High-specificity semantic boundaries ---
        # OCR should win over image processing/classification whenever the goal is
        # extracting written characters from visual material.
        if has_any(["ocr", "optical character"]):
            return "ocr"
        if (has_any(["scan", "scanned", "photographed document", "receipt", "paperwork", "page image"])
                and has_any(["extract text", "read text", "recognize text", "read characters", "characters", "words", "convert to editable text"])):
            return "ocr"
        if has_any(["image-to-text", "text extraction from images", "extract the text from", "turn scans into text"]):
            return "ocr"

        # Strong text-routing intent should beat incidental modality mentions such as
        # "audio model" when the user explicitly says the input is text/email/tickets.
        if (has_any(["messages", "support messages", "tickets", "support tickets", "emails", "email requests", "complaints", "customer chats", "chat messages", "text tickets"])
                and has_any(["route", "sort", "assign", "direct", "place", "label", "triage", "categorize"])
                and (has_any(["queue", "queues", "category", "categories", "bucket", "buckets", "department", "departments", "team", "teams", "intent"])
                     or has_any(["billing", "delivery", "account", "technical", "payment", "shipping", "login", "product-support"]))
                and not has_any(["transcribe", "transcription", "speech to text"])):
            return "nlp_classification"

        # Existing-task semantic guards prevent generic new-task rules from
        # swallowing older workload families.
        if has_any(["detect what is happening", "camera views"] ) and has_any(["detect", "identify", "spot", "locate"]):
            return "object_detection"
        if has_any(["image-recognition service", "image recognition service", "classification jobs from cameras", "classification jobs from camera"]):
            return "image_classification"
        if has_any(["spoken-audio processing", "spoken audio processing", "spoken audio to text", "voice transcription"]):
            return "speech_to_text"
        if has_any(["log events", "application events", "application logs", "event pipeline", "telemetry-like application events"]):
            return "log_processing"

        # Segmentation is the task when the output is masks / regions / pixel labels.
        if has_any(["semantic segmentation", "instance segmentation", "pixel segmentation", "pixel-wise labeling", "pixel wise labeling"]):
            return "image_segmentation"
        if (has_any(["image", "images", "photo", "photos", "pictures", "street photos"])
                and has_any(["mask", "masks", "mask generation", "pixel mask", "pixel masks", "pixel labels", "pixel-level", "regions", "region labeling", "region labels"])
                and has_any(["segment", "separate", "label", "partition", "region", "delineate"]
                            )):
            return "image_segmentation"

        # Speech synthesis: written/text source -> newly generated spoken output.
        # "spoken reading" is a generation direction, not transcription; it must win
        # before the generic speech-to-text fallback.
        if has_any(["speech synthesis", "text-to-speech", "text to speech", "tts", "voice synthesis"]):
            return "speech_synthesis"
        if (has_any(["written text", "written", "text", "script", "announcements", "notices", "articles", "paragraphs"])
                and has_any(["spoken reading", "spoken version", "spoken output", "spoken form", "read aloud", "aloud", "narration", "voiceover", "generated voice", "speech audio"])
                and has_any(["generate", "turn", "convert", "produce", "render", "create", "synthesize", "make"])
                and not has_any(["transcribe", "transcription", "speech to text", "speech-to-text", "caption", "dictation"])):
            return "speech_synthesis"
        if (has_any(["written", "text", "dialogue", "dialog", "script", "announcements", "document", "article", "paragraphs"])
                and has_any(["spoken audio", "spoken version", "read aloud", "aloud", "voice", "narration", "voiceover", "speech", "playback", "playable audio", "audio clips"])
                and has_any(["generate", "turn", "convert", "produce", "render", "create", "synthesize", "read"])):
            return "speech_synthesis"

        # General signal processing must win over audio classification when the
        # request is about filtering/denoising/resampling/feature extraction on
        # sampled waveforms, even when a microphone/audio source is mentioned.
        early_signal_context = has_any([
            "signal", "signals", "waveform", "waveforms", "vibration", "vibration traces", "accelerometer",
            "sensor waveform", "acoustic waveform", "acoustic trace", "acoustic traces", "sampled data", "sampled signal",
            "sampled signals", "sampled acoustic", "microphone signal", "microphone signals", "audio signal",
            "audio signals", "audio waveform", "audio waveforms", "time-domain measurements", "sampled measurements"
        ])
        early_signal_ops = has_any([
            "filter", "filtering", "remove noise", "denoise", "smooth", "resample",
            "wavelet", "noise reduction", "spectral analysis", "frequency-domain",
            "frequency domain", "digital filtering", "derive signal features", "derive features",
            "signal features", "extract signal features", "extract features", "compute features", "waveform features",
            "extract features from the waveform", "measure spectral characteristics", "calculate signal features"
        ])
        if early_signal_context and early_signal_ops:
            return "signal_processing"

        # Audio classification structural gate: acoustic/audio clips + explicit assignment to
        # sound classes/categories. This outranks generic image classification when the modality
        # is clearly acoustic, even when the wording uses "class" rather than "classify".
        if (has_any(["audio", "audio clip", "audio clips", "acoustic", "acoustic clip", "acoustic clips", "sound", "sounds", "recording", "recordings", "field recording", "field recordings"])
                and has_any(["class", "classify", "classification", "category", "categories", "label", "tag", "assign", "determine", "decide", "recognize", "identify"])
                and has_any(["belongs to", "sound class", "acoustic class", "sound category", "acoustic category", "event", "events", "types of sounds", "sound types"])
                and not has_any(["transcribe", "transcription", "speech-to-text", "speech to text", "caption", "dictation"])):
            return "audio_classification"

        # Audio classification: when short recordings contain multiple acoustic event
        # categories and the user asks to distinguish/tell them apart, treat that as
        # classification even without the literal word "classify". This must outrank
        # generic anomaly detection, whose intent is deviation from an expected baseline.
        audio_event_source = has_any([
            "audio", "recording", "recordings", "sound clips", "sound clip", "acoustic events",
            "acoustic recordings", "microphone recordings", "field recordings", "room recordings"
        ])
        audio_event_operation = has_any([
            "tell apart", "distinguish", "differentiate", "separate", "identify", "recognize",
            "label", "tag", "assign to categories", "put into categories", "determine which sound",
            "which sound is", "which sounds are"
        ])
        audio_event_target = has_any([
            "types of sounds", "sound types", "sound categories", "acoustic categories",
            "events", "event types", "acoustic events", "machine hum", "glass breakage",
            "footsteps", "speech", "music", "alarm", "siren", "dog bark", "engine noise"
        ])
        if audio_event_source and audio_event_operation and audio_event_target and not has_any([
            "transcribe", "transcription", "caption", "dictation", "spoken audio to text",
            "baseline", "normal", "expected behavior", "unusual", "anomaly", "outlier", "fault"
        ]):
            return "audio_classification"
        if has_any(["audio classification", "sound classification", "acoustic classification", "sound event classification"]):
            return "audio_classification"
        if (has_any(["audio", "recordings", "recording", "sounds", "acoustic", "acoustic events", "sound clips", "microphone", "microphone clips"])
                and has_any(["classify", "classification", "tag", "tagging", "categorize", "category", "categories", "sort", "assign", "identify", "label"])
                and not has_any(["transcribe", "transcription", "caption", "dictation", "spoken audio to text"])):
            return "audio_classification"

        # Text/conversation classification: conversation/help-line source + topic/department
        # routing objective. Do not let the mere noun "conversation" fall to STT unless
        # there is explicit audio/speech/transcription wording.
        if (has_any(["conversation", "conversations", "help-line", "helpline", "customer conversation", "service conversation", "dialogue", "dialog"])
                and has_any(["label", "classify", "categorize", "category", "topic", "intent", "sort", "assign", "dispatch", "route", "direct"])
                and has_any(["department", "team", "teams", "queue", "queues", "topic", "topics", "intent", "category", "categories"])
                and not has_any(["audio", "recording", "recordings", "microphone", "transcribe", "transcription", "speech-to-text", "speech to text", "caption", "voice"])):
            return "nlp_classification"

        # Speech-to-text requires a speech/audio input and a transcription/captioning goal.
        # A noun such as "meeting transcript" alone is NOT enough to classify as STT.
        if has_any(["speech-to-text", "speech to text", "voice transcription", "live captions"]):
            return "speech_to_text"
        if (has_any(["speech", "spoken", "voice", "audio", "recording", "microphone"])
                and has_any(["transcribe", "transcription", "caption", "captions", "dictate", "dictation", "spoken words into text", "convert speech into text"])):
            return "speech_to_text"

        # Video task boundaries: explicit transcoding first; generic frame/video
        # processing next; streaming only when delivery/playback is the goal.
        if has_any(["video transcoding", "transcode video", "transcoding", "video encoding", "encode clips", "convert video format", "reformat clips"]):
            return "video_transcoding"
        video_operation = has_any([
            "decode frames", "decode video", "resize frames", "resize video", "blur frames", "blur the frames",
            "filter video frames", "process video frames", "per-frame", "frame-by-frame", "frame processing",
            "extract frames", "sample frames", "keep every fifth frame", "keep every nth frame", "crop video",
            "rotate video frames", "transform frames", "video filtering", "video manipulation", "frame operations",
            "analyze footage frame by frame", "process footage frame by frame"
        ])
        video_analysis_without_detection = has_any(["video analysis", "analyze footage", "inspect footage", "analyze the video", "process recorded video"])
        if (has_any(["video", "videos", "footage", "camera feed", "camera feeds", "camera stream", "camera streams", "video feed", "video frames"])
                and (video_operation or video_analysis_without_detection)
                and not has_any(["transcode", "transcoding", "encode clips", "video encoding", "serve live video", "deliver live video"])):
            return "video_processing"
        if has_any(["video streaming", "streaming video", "video delivery", "live channel", "playback to viewers", "serve live video", "broadcast live video"]):
            return "video_streaming"
        # "live feeds" by itself can mean streaming or processing. Only use the
        # streaming class when delivery/viewer language is present.
        if has_any(["live feed", "live feeds", "live camera feed"]) and has_any(["viewers", "watch", "deliver", "serve", "broadcast", "playback", "monitoring dashboard"]):
            return "video_streaming"

        # Object detection needs an actual detection/object-identification intent;
        # generic words such as camera/footage must not steal video processing.
        if has_any(["object detection", "detect objects", "detect people", "detect vehicles", "pedestrian detection", "vehicle detection"]):
            return "object_detection"
        if (has_any(["detect", "spot", "locate", "find", "identify"])
                and has_any(["objects", "object", "people", "persons", "vehicles", "cars", "pedestrians", "targets"])
                and has_any(["image", "images", "photo", "photos", "camera", "frame", "frames", "video", "footage"])):
            return "object_detection"

        if has_any(["image classification", "classify images", "image classifier", "image recognition"]):
            return "image_classification"
        if (has_any(["images", "photos", "pictures", "camera", "cameras"] )
                and has_any(["classify", "classification", "categorize", "label"])
                and not has_any(["mask", "pixel", "segments", "regions"])):
            return "image_classification"

        # Translation: require language conversion semantics. The common language
        # names below are deliberately only auxiliary anchors; explicit "from X to Y"
        # / "written in X and render in Y" phrasing is also supported.
        language_names = ["english", "spanish", "french", "german", "italian", "portuguese", "russian", "arabic", "hindi", "bengali", "tamil", "telugu", "kannada", "malayalam", "marathi", "gujarati", "punjabi", "urdu", "chinese", "mandarin", "japanese", "korean", "vietnamese", "thai", "turkish", "dutch", "polish", "swedish", "norwegian", "danish", "finnish", "greek", "hebrew"]
        language_mentions = sum(1 for x in language_names if re.search(r"\b" + re.escape(x) + r"\b", t))
        if has_any(["machine translation", "language translation", "automatic translation", "cross-language conversion", "translate text"]):
            return "translation"
        if language_mentions >= 2 and has_any(["translate", "translation", "render", "localize", "localise", "convert", "rewrite", "turn"]):
            return "translation"
        if language_mentions >= 2 and has_any(["version", "versions", "translated copy", "target-language version", "copies", "copy"]) and has_any(["produce", "create", "generate", "provide", "deliver"]):
            return "translation"
        if regex(r"\b(?:written|text|content|documents?|product descriptions?|manuals?)\s+in\s+[a-z-]+.{0,80}\b(?:into|to)\s+[a-z-]+\b") and has_any(["language", "translate", "render", "localize", "localise", "turn"]):
            return "translation"

        # Summarization: document/transcript/report compression into a shorter digest.
        if has_any(["text summarization", "document summarization", "abstractive summarization", "text summarizer"]):
            return "summarization"
        if (has_any(["summarize", "summarise", "condense", "shorten", "shrink", "digest", "boil", "boil down", "key points", "main takeaways", "executive summary", "reduce to a summary", "compact summary", "make a brief", "create a brief", "produce a brief"])
                and has_any(["document", "documents", "text", "transcript", "transcripts", "meeting", "meeting notes", "meeting record", "meeting transcript", "report", "reports", "article", "articles", "passage", "paragraphs", "minutes", "record"])
                and not has_any(["sensor readings", "telemetry readings", "aggregate sensor", "database"])):
            return "summarization"
        if (has_any(["report", "reports", "case report", "incident report", "incident reports", "narrative", "narratives", "incident narrative", "incident narratives", "writeup", "write-up", "paper", "papers", "document", "documents", "briefing material", "notes"])
                and has_any(["brief", "briefs", "briefing note", "briefing notes", "concise", "digest", "key findings", "action items", "main findings", "main points"])
                and has_any(["reduce", "shorten", "shrink", "condense", "turn", "convert", "produce", "create", "make", "compress"])):
            return "summarization"
        if (has_any(["decisions", "action items", "unresolved issues", "main points"])
                and has_any(["meeting", "transcript", "meeting notes", "minutes"])
                and has_any(["reduce", "shorten", "extract", "compact", "condense"])
                and not has_any(["speech", "audio", "recording", "microphone"])):
            return "summarization"

        # NLP classification: textual input is being assigned to categories/intents.
        if has_any(["nlp classification", "text classification", "intent classification", "topic classification", "sentiment classification", "document classification"]):
            return "nlp_classification"
        if (has_any(["text", "messages", "support messages", "tickets", "support tickets", "documents", "emails", "reviews", "utterances", "sentences"])
                and has_any(["classify", "classification", "categorize", "route", "label", "sort", "assign", "place", "direct"])
                and has_any(["intent", "topic", "sentiment", "category", "categories", "class", "classes", "spam", "priority", "queue", "queues", "bucket", "buckets", "department", "team", "billing", "delivery", "technical", "account"])
                and not has_any(["image", "audio", "video", "api", "http", "database"])):
            return "nlp_classification"

        if (has_any(["route", "sort", "assign", "direct", "place"])
                and has_any(["messages", "requests", "tickets", "emails", "queries"])
                and has_any(["queues", "queue", "categories", "buckets", "departments", "teams"])):
            return "nlp_classification"

        # Recommendation: person/account/profile context + historical or stated preferences
        # + a selection/ranking action. The target can be called an item, product, catalog
        # entry, merchandise, listing, content candidate, etc. This structural rule must
        # not require a narrow noun such as "products" because users often omit it.
        recommendation_subject = has_any([
            "customer", "customers", "user", "users", "reader", "readers", "shopper", "shoppers",
            "viewer", "viewers", "account", "accounts", "profile", "profiles", "consumer", "consumers",
            "subscriber", "subscribers", "each person", "per person"
        ])
        recommendation_context = has_any([
            "history", "purchase history", "purchases", "buying history", "click history", "clicks",
            "ratings", "preferences", "stated preferences", "past behavior", "past purchases",
            "previously viewed", "reading history", "browsing history", "user profile", "customer profile",
            "what they bought", "what they viewed", "what they liked", "their tastes", "their interests",
            "past activity", "prior activity"
        ])
        recommendation_action = has_any([
            "recommend", "recommendation", "suggest", "select", "choose", "order", "rank", "ranking",
            "personalize", "personalized", "surface", "prioritize", "put the best options first",
            "return the best matches", "find the best matches", "match each"
        ])
        recommendation_target = has_any([
            "products", "product", "items", "item", "articles", "content", "movies", "songs",
            "candidates", "candidate products", "catalog", "catalog items", "catalog entries",
            "merchandise", "listings", "offers", "options", "choices", "recommendations", "results"
        ])
        if recommendation_subject and recommendation_context and recommendation_action and (recommendation_target or has_any(["for each", "for every"])):
            return "recommendation"
        if has_any(["recommender system", "recommendation engine", "personalized recommendations"]):
            return "recommendation"
        if (has_any(["recommend", "recommendation", "suggest", "suggestions", "rank", "ranking", "personalize", "personalized"])
                and has_any(["customer", "user", "reader", "shopper", "viewer", "account"])
                and has_any(["history", "clicks", "click history", "ratings", "preferences", "purchases", "bought before", "bought", "past behavior", "previously viewed", "reading history", "profile"])
                and has_any(["items", "products", "articles", "content", "movies", "songs", "candidate", "candidates", "shortlist"])):
            return "recommendation"
        if (has_any(["customer", "user", "reader", "shopper", "viewer", "account"])
                and has_any(["history", "clicks", "click history", "ratings", "preferences", "purchases", "bought before", "bought", "past behavior", "previously viewed", "reading history", "profile"])
                and has_any(["relevant", "most relevant", "top", "next", "personalize", "personalized", "place at the top", "choose"])
                and has_any(["items", "products", "articles", "content", "movies", "songs", "candidate", "candidates", "shortlist"])):
            return "recommendation"

        # Forecasting: temporal history -> future values.
        if has_any(["time-series forecasting", "time series forecasting", "sequence forecasting"]):
            return "time_series_forecasting"
        if (has_any(["historical", "history", "past behavior", "past data", "past readings", "past measurements", "preceding sequence", "previous observations", "time series", "timestamped"])
                and has_any(["forecast", "predict", "future", "project forward", "project the series", "tomorrow", "following day", "next hour", "next day", "next week", "next values", "future readings"])
                and not has_any(["anomaly", "outlier", "abnormal"])):
            return "time_series_forecasting"

        # Anomaly detection: identify deviations from an expected baseline.
        if has_any(["anomaly detection", "outlier detection", "fault detection", "novelty detection"]):
            return "anomaly_detection"
        if has_any(["raise alerts", "raise an alert", "alert when", "alert if", "alert on"]) and has_any(["atypical", "unusual", "abnormal", "deviation", "outlier", "fault", "looks unlike", "unlike the established", "unlike normal"]):
            return "anomaly_detection"
        if (has_any(["detect", "flag", "identify", "spot", "find"])
                and has_any(["anomalies", "outliers", "abnormal", "unusual", "unusual events", "unexpected events", "abnormal events", "measurement becomes atypical", "becomes atypical", "deviate from normal", "deviations", "faults", "departures from normal"])
                and (has_any(["baseline", "normal", "expected behavior", "historical pattern", "threshold", "operating pattern"]) or has_any(["unusual events", "unexpected events", "abnormal events"]))):
            return "anomaly_detection"

        # Graph workloads: explicit nodes/edges/topology/path algorithms.
        if has_any(["graph processing", "graph analytics", "graph traversal", "graph algorithms"]):
            return "graph_processing"
        if (has_any(["nodes and edges", "vertices and edges", "graph", "network topology", "adjacency list"])
                and has_any(["traverse", "traversal", "shortest path", "centrality", "connected components", "pagerank", "graph algorithm", "graph computation", "walk the graph"])):
            return "graph_processing"

        # Simulation and optimization boundaries.
        if has_any(["monte carlo", "stochastic monte carlo"]):
            return "monte_carlo"
        if has_any(["scientific simulation", "physics simulation", "numerical simulation", "molecular dynamics", "time-step simulation", "simulate a physical system"]):
            return "scientific_simulation"
        if (has_any(["simulate", "simulation", "solver", "numerically model", "model how", "model the evolution", "model the physical", "computational experiment"])
                and has_any(["physics", "particles", "material", "fluid", "mechanical system", "physical system", "loads over time", "time steps"])):
            return "scientific_simulation"

        if has_any(["numerical optimization", "constrained optimization", "objective minimization", "parameter optimization"]):
            return "numerical_optimization"
        if (has_any(["optimize", "optimization", "minimize", "maximize", "best values", "best setting", "best feasible settings", "optimal values", "find the optimum", "search the design space"])
                and has_any(["variables", "parameters", "objective", "cost function", "design variables", "bounds", "constraint", "constraints", "constrained", "constraints on", "feasible"])):
            return "numerical_optimization"

        # ETL/data-preparation flows are distinct from log processing/map-reduce.
        if has_any(["etl", "extract transform load", "extract-transform-load", "etl pipeline"]):
            return "etl_data_processing"
        if (has_any(["extract", "ingest", "load", "transform", "clean", "normalize", "join"])
                and has_any(["data pipeline", "dataset", "warehouse", "data lake", "tables", "records"])
                and has_any(["load into", "write to", "prepare for analysis", "transform and load", "clean and load", "ingest and transform"])):
            return "etl_data_processing"

        # Encryption/cryptographic processing.
        if has_any(["encryption", "cryptographic processing", "cryptographic transforms", "cryptographic transformation", "cryptographic protection", "secure the data using cryptographic", "encrypt data", "decrypt data", "aes encryption", "symmetric cipher", "symmetric protection", "cipher", "ciphering", "cryptography workload", "ciphertext", "plaintext"]):
            return "encryption"

        # General signal processing should beat FFT when FFT is only one step in a
        # broader filtering/noise/waveform pipeline. A standalone Fourier workload
        # remains FFT.
        if has_any(["fft", "fast fourier", "fourier transform", "frequency-domain transforms", "frequency domain transforms"]) and not has_any(["filter", "filtering", "remove noise", "denoise", "smooth", "resample", "wavelet", "noise reduction", "derive signal features", "signal features"]):
            return "fft"
        signal_context = has_any(["signal", "waveform", "vibration", "accelerometer", "sensor waveform", "acoustic waveform", "sampled data"])
        signal_ops = has_any(["filter", "filtering", "remove noise", "denoise", "smooth", "resample", "wavelet", "spectral analysis", "frequency-domain", "frequency domain", "digital filtering", "noise reduction", "derive signal features", "signal features", "extract signal features", "waveform features"])
        if signal_context and signal_ops:
            return "signal_processing"
        if has_any(["fft", "fast fourier", "fourier transform", "frequency-domain transforms", "frequency domain transforms"]):
            return "fft"
        if has_any(["signal processing", "digital signal processing", "dsp", "waveform processing"]):
            return "signal_processing"

        # Scientific/engineering computation gets structural/engineering semantics
        # before generic matrix compute.
        engineering_terms = [
            "structural mechanics", "stress", "stresses", "strain", "strains", "deformation", "deformations",
            "displacement", "displacements", "finite element", "finite-element", "fea", "load cases", "structural analysis",
            "beam", "truss", "bridge", "pressure field", "thermal analysis", "heat transfer", "fluid dynamics",
            "engineering design", "engineering model", "engineering analysis", "mechanical design", "mechanical model", "design model", "design evaluation", "material properties", "mechanical structure", "engineered structure", "structure responds", "structural response", "calculated responses"
        ]
        if has_any(engineering_terms) and has_any(["calculate", "compute", "evaluate", "solve", "analyze", "analysis", "model", "cases"]):
            return "scientific_engineering_workloads"
        if has_any(["scientific workload", "engineering workload", "scientific computing", "engineering computation", "technical computation"]):
            return "scientific_engineering_workloads"

        # LLM inference is the general language-model serving class. Specific user
        # objectives (translation, summarization, classification) have already won.
        if has_any(["llm inference", "large language model inference", "language model serving", "llm serving", "large language model serving", "serve a language model", "host a language model", "generative model serving", "conversational model", "chat model", "language model"]):
            return "llm_inference"
        if has_any(["model inference", "ml inference", "ai inference", "inference requests"]):
            return "model_inference"

        # Existing broad classes; avoid overly generic camera/video words.
        if (has_any(["hot", "in memory", "memory-resident", "cached", "cached lookup"])
                and has_any(["lookup", "lookups", "reads", "repeated", "frequent requests", "session"] )
                and has_any(["cache", "avoid the database", "without hitting the database", "rather than the database", "database"])):
            return "cache"
        if has_any(["image processing", "process images", "resize images", "thumbnail generation", "photo preprocessing", "image manipulation"]):
            return "image_processing"
        if has_any(["web api", "rest api", "restful api", "http endpoint", "api endpoint", "http service"]):
            return "web_api"
        if has_any(["database", "postgres", "mysql", "sql database", "sql queries"]):
            return "database"
        if has_any(["redis", "cache", "cached lookup"]):
            return "cache"
        if has_any(["sensor aggregation", "aggregate sensor", "sensor data aggregation", "combine sensor readings", "aggregate measurements"]):
            return "sensor_aggregation"
        if has_any(["log processing", "log events", "log ingestion", "application logs"]):
            return "log_processing"
        if has_any(["text processing", "text jobs"]):
            return "text_processing"
        if has_any([
            "compression", "compress data", "compress files", "shrink files", "shrink the files",
            "reduce file size", "reduce the file size", "make files smaller", "make the files smaller",
            "pack files more tightly", "compact files", "compact the files", "reduce storage size",
            "reduce transfer size", "smaller file representation"
        ]):
            return "compression"
        if has_any(["file service", "file server", "shared files"]):
            return "file_service"
        if has_any(["cluster monitoring", "monitor hosts", "metrics per host", "monitoring dashboard", "host metrics"]):
            return "cluster_monitoring"
        if has_any(["mapreduce", "map reduce"]):
            return "map_reduce"
        if has_any(["video streaming", "streaming video", "video delivery"]):
            return "video_streaming"

        return ml_task

    def _preference(self, text, ml):
        """Explicit heterogeneous preference must not be shadowed by generic preferences."""
        t = text.lower()
        if any(k in t for k in PREF_KEYWORDS["heterogeneous_preferred"]):
            return "heterogeneous_preferred"
        if any(k in t for k in PREF_KEYWORDS["minimum_nodes"]):
            return "minimum_nodes"
        if any(k in t for k in PREF_KEYWORDS["balanced"]):
            return "balanced"
        return ml

    def _burst(self,text,ml):
        t=text.lower()
        if any(k in t for k in BURST_WORDS):
            return 1
        return ml

    @staticmethod
    def _capacity(h):
        """Exact queue-capacity abstraction used by Model 2."""
        ram_mb = float(h["ram_gb"]) * 1024.0
        return max(2, int(math.floor(
            ram_mb * 1024.0 * QUEUE_BUDGET_FRACTION / REQUEST_FOOTPRINT_KB
        )))

    @staticmethod
    def _transfer_time(h, payload_kb):
        """Transfer time for one *work unit* on a node (seconds).

        The payload is task-dependent: Model 1 derives payload-per-work-unit as
        request payload / normalized work factor so Model 1 and Model 2 share
        the same unit of work.
        """
        payload_kb = max(0.0, float(payload_kb))
        return (payload_kb * 8.0) / (float(h["network_mbps"]) * 1000.0)

    @classmethod
    def _effective_capacity(cls, h, payload_per_work_unit_kb):
        """Per-node capacity in work units/sec, limited by CPU or network."""
        mu = max(0.0, float(h["mu_model"]))
        tt = cls._transfer_time(h, payload_per_work_unit_kb)
        network_capacity = (1.0 / tt) if tt > 0 else float("inf")
        return min(mu, network_capacity)

    @staticmethod
    def _effective_concurrency(request_rate_rps, latency_target_ms, parallelism):
        """Estimate concurrently resident requests/work units for RAM planning.

        Explicit parallelism is treated as a concurrency floor. When a latency
        target is available, Little's-Law-style demand (rate * latency) provides
        a second floor so high-throughput, latency-sensitive workloads do not
        look like a one-request-at-a-time workload. This is a planning estimate,
        not a physical measurement of runtime concurrency.
        """
        rate = max(0.0, float(request_rate_rps))
        latency_s = max(0.0, float(latency_target_ms)) / 1000.0
        parallel = max(1, int(round(float(parallelism))))
        latency_concurrency = int(math.ceil(rate * latency_s)) if rate > 0 and latency_s > 0 else 0
        return max(1, parallel, latency_concurrency)

    def _memory_requirements(self, cluster, request_rate_rps, latency_target_ms, parallelism, mem_mb):
        effective_concurrency = self._effective_concurrency(
            request_rate_rps, latency_target_ms, parallelism
        )
        total_working_set_mb = float(mem_mb) * effective_concurrency
        per_node_concurrency = int(math.ceil(effective_concurrency / len(cluster)))
        per_node_working_set_mb = float(mem_mb) * per_node_concurrency
        usable_ram = [float(h["ram_gb"]) * 1024.0 * RAM_WORKING_FRACTION for h in cluster]
        total_usable_ram_mb = sum(usable_ram)
        per_node_ok = all(ram >= per_node_working_set_mb for ram in usable_ram)
        total_ok = total_usable_ram_mb >= total_working_set_mb
        return {
            "effective_concurrency": effective_concurrency,
            "total_working_set_mb": total_working_set_mb,
            "per_node_concurrency": per_node_concurrency,
            "per_node_working_set_mb": per_node_working_set_mb,
            "total_usable_ram_mb": total_usable_ram_mb,
            "per_node_ok": per_node_ok,
            "total_ok": total_ok,
        }

    def _feasible(self, cluster, lam, request_rate_rps, burst_factor, payload_kb,
                  payload_per_work_unit_kb, mem_mb, latency_target_ms, parallelism):
        if not cluster:
            return False

        # Effective load-bearing capacity. lam is Model 1's normalized work-unit
        # arrival rate, while each node's usable capacity is the slower of its CPU
        # service rate and its network transfer rate for the same work-unit payload.
        required_capacity = float(lam) * float(burst_factor) / CPU_TARGET_UTIL
        total_effective_capacity = sum(
            self._effective_capacity(h, payload_per_work_unit_kb) for h in cluster
        )
        if total_effective_capacity < required_capacity:
            return False

        # RAM scales with concurrently resident work rather than with one request.
        # Per-node memory is checked after evenly distributing the estimated
        # concurrent work across the cluster.
        memory = self._memory_requirements(
            cluster, request_rate_rps * burst_factor, latency_target_ms, parallelism, mem_mb
        )
        if not memory["per_node_ok"] or not memory["total_ok"]:
            return False

        # Network capacity is heterogeneous-aware: traffic need not be split equally.
        # The aggregate network budget uses the same 70% headroom target as effective
        # service-capacity sizing, while per-node CPU/network limits are represented
        # by each node's effective capacity above.
        if request_rate_rps > 0 and payload_kb > 0:
            required_mbps = float(request_rate_rps) * float(burst_factor) * float(payload_kb) * 8.0 / 1000.0
            network_budget_mbps = CPU_TARGET_UTIL * sum(float(h["network_mbps"]) for h in cluster)
            if required_mbps > network_budget_mbps:
                return False

        return True

    def _cluster_key(self, cluster, lam, payload_per_work_unit_kb, pref, heterogeneous=False):
        total_effective_capacity = sum(
            self._effective_capacity(h, payload_per_work_unit_kb) for h in cluster
        )
        utilization = float(lam) / max(total_effective_capacity, 1e-12)
        ram_total = sum(float(h["ram_gb"]) for h in cluster)
        max_generation = max(int(h["generation"]) for h in cluster)

        if pref in ("minimum_nodes", "balanced"):
            return (len(cluster), abs(utilization - 0.60), total_effective_capacity, ram_total, -max_generation)
        if heterogeneous:
            # Prefer a compact heterogeneous cluster while avoiding unnecessary
            # overprovisioning. The number of distinct types is a secondary tie-break.
            distinct = len({h["node_type_id"] for h in cluster})
            return (len(cluster), abs(utilization - 0.60), total_effective_capacity, -distinct, ram_total, -max_generation)
        return (len(cluster), -max_generation, -ram_total, total_effective_capacity)

    def _plan_cluster(self, lam, request_rate_rps, burst_factor, payload_kb, payload_per_work_unit_kb, mem_mb, latency_target_ms, parallelism, pref):
        hardware = [self.hardware[k] for k in self.NODE_TYPES if k in self.hardware]
        if not hardware:
            raise RuntimeError("Hardware catalog is empty.")

        feasible = []

        # Homogeneous search: a homogeneous cluster is a valid special case of
        # the same variable-length cluster representation.
        for h in hardware:
            for n in range(1, MAX_NODES + 1):
                cluster = [h] * n
                if self._feasible(cluster, lam, request_rate_rps, burst_factor, payload_kb, payload_per_work_unit_kb, mem_mb, latency_target_ms, parallelism):
                    feasible.append((self._cluster_key(cluster, lam, payload_per_work_unit_kb, pref), cluster))
                    break

        # Heterogeneous search: find the smallest feasible node count first,
        # then choose the best two-type mixture at that count. This keeps the
        # search exact for the supported two-type heterogeneous space without
        # exploding to an unnecessary search over larger clusters.
        if pref == "heterogeneous_preferred" and len(hardware) >= 2:
            best_hetero = None
            for total_n in range(2, MAX_NODES + 1):
                candidates = []
                for i, a in enumerate(hardware):
                    for b in hardware[i + 1:]:
                        for na in range(1, total_n):
                            nb = total_n - na
                            cluster = [a] * na + [b] * nb
                            if a["model"] == b["model"]:
                                continue
                            if not self._feasible(cluster, lam, request_rate_rps, burst_factor, payload_kb, payload_per_work_unit_kb, mem_mb, latency_target_ms, parallelism):
                                continue
                            key = self._cluster_key(cluster, lam, payload_per_work_unit_kb, pref, heterogeneous=True)
                            candidates.append((key, cluster))
                if candidates:
                    best_hetero = min(candidates, key=lambda x: x[0])
                    break
            if best_hetero is not None:
                feasible.append(best_hetero)

        if pref == "heterogeneous_preferred":
            # The preference is explicit: when a feasible mixed-node solution exists,
            # return that solution instead of allowing a homogeneous tie-breaker to
            # defeat the preference.
            if best_hetero is not None:
                return best_hetero[1]

        if feasible:
            return min(feasible, key=lambda x: x[0])[1]

        # If the requested workload cannot fit within MAX_NODES under the hard
        # constraints, return the strongest real node profile at MAX_NODES and let
        # the caller expose the resulting overload status. No synthetic device is
        # invented and n never silently exceeds the documented planner bound.
        strongest = max(hardware, key=lambda h: self._effective_capacity(h, payload_per_work_unit_kb))
        return [strongest] * MAX_NODES

    def predict(self,request):
        if not request or not request.strip():
            raise ValueError("Request is empty.")
        ml_task, ml_burst, ml_pref=self._ml_classify(request)
        task=self._task_from_keywords(request,ml_task)
        _conf=self._task_confidence(request, task)
        is_bursty=self._burst(request,ml_burst)
        pref=self._preference(request,ml_pref)

        import numex as _N
        rr=self._extract_rate(request)
        _mem_n,_pay_n=_N.size_fields(request)
        payload=_pay_n if _pay_n is not None else self._extract_payload(request)
        mem=_mem_n if _mem_n is not None else self._extract_memory(request)
        _lat_n=_N.latency_ms(request)
        latency=_lat_n if _lat_n is not None else self._extract_latency(request)
        parallel=self._extract_parallelism(request)
        _prov={"request_rate_rps":"extracted" if rr is not None else "default",
               "payload_kb":"extracted" if payload is not None else "default",
               "memory_per_request_mb":"extracted" if mem is not None else "default",
               "latency_target_ms":"extracted" if latency is not None else "default",
               "parallelism":"extracted" if parallel is not None else "default"}

        # Reasonable defaults where the user omitted a quantity.
        rr=rr if rr is not None else 10.0
        task_defaults={
            "web_api":(10.0,1.0,200.0),
            "database":(5.0,2.0,100.0),
            "cache":(5.0,1.0,10.0),
            "mqtt":(1.0,0.5,500.0),
            "sensor_aggregation":(1.0,0.5,500.0),
            "object_detection":(250.0,4.0,200.0),
            "image_classification":(250.0,2.0,500.0),
            "ocr":(250.0,2.0,500.0),
            "speech_to_text":(64.0,4.0,1000.0),
            "video_transcoding":(2000.0,8.0,2000.0),
            "video_streaming":(1000.0,4.0,500.0),
            "image_processing":(250.0,2.0,500.0),
            "log_processing":(5.0,1.0,250.0),
            "text_processing":(5.0,1.0,500.0),
            "compression":(100.0,2.0,1000.0),
            "fft":(10.0,1.0,250.0),
            "matrix_compute":(10.0,4.0,1000.0),
            "monte_carlo":(10.0,4.0,5000.0),
            "file_service":(1000.0,2.0,250.0),
            "cluster_monitoring":(2.0,0.5,1000.0),
            "model_inference":(250.0,4.0,500.0),
            "map_reduce":(10.0,2.0,1000.0),
            "image_segmentation":(300.0,8.0,500.0),
            "speech_synthesis":(40.0,8.0,1000.0),
            "audio_classification":(80.0,4.0,1000.0),
            "nlp_classification":(120.0,2.0,300.0),
            "translation":(80.0,5.0,800.0),
            "summarization":(40.0,6.0,2000.0),
            "llm_inference":(20.0,12.0,2000.0),
            "recommendation":(150.0,3.0,300.0),
            "time_series_forecasting":(60.0,4.0,1000.0),
            "anomaly_detection":(100.0,3.0,500.0),
            "graph_processing":(30.0,8.0,1500.0),
            "video_processing":(300.0,10.0,2000.0),
            "scientific_simulation":(20.0,12.0,5000.0),
            "numerical_optimization":(20.0,8.0,5000.0),
            "etl_data_processing":(20.0,6.0,2000.0),
            "encryption":(200.0,2.0,500.0),
            "signal_processing":(200.0,3.0,1000.0),
            "scientific_engineering_workloads":(25.0,8.0,3000.0),
            "camera_to_database_pipeline":(500.0,4.0,300.0),
            "sensor_to_database_pipeline":(1.0,1.0,500.0),
            "api_cache_database_pipeline":(10.0,2.0,100.0),
            "multimodal_ai_pipeline":(500.0,8.0,500.0),
        }
        d_payload,d_mem,d_latency=task_defaults.get(task,(10.0,2.0,200.0))
        payload=payload if payload is not None else d_payload
        mem=mem if mem is not None else d_mem
        latency=latency if latency is not None else d_latency
        parallel=parallel if parallel is not None else 1
        _bf_n=_N.burst_factor(request, rr)
        if _bf_n is not None:
            bf=_bf_n; is_bursty=1 if _bf_n>1.0 else is_bursty; _prov["burst_factor"]="extracted"
        else:
            bf=self._extract_burst_factor(request,is_bursty); _prov["burst_factor"]="extracted" if re.search(r"(\d+(?:\.\d+)?)\s*x\b",request.lower()) else ("default" if is_bursty else "n/a")
        effective_concurrency = self._effective_concurrency(rr * bf, latency, parallel)
        working_set_mb = float(mem) * effective_concurrency

        base_work_factor = TASK_COMPLEXITY.get(task, 8.0)
        work_factor = base_work_factor * MODEL2_LOAD_SCALE
        lam_lb = rr * work_factor
        payload_per_work_unit_kb = float(payload) / max(float(work_factor), 1e-12)

        cluster = self._plan_cluster(
            lam=lam_lb,
            request_rate_rps=rr,
            burst_factor=bf,
            payload_kb=payload,
            payload_per_work_unit_kb=payload_per_work_unit_kb,
            mem_mb=mem,
            latency_target_ms=latency,
            parallelism=parallel,
            pref=pref,
        )
        total_mu = sum(float(h["mu_model"]) for h in cluster)
        total_effective_capacity = sum(
            self._effective_capacity(h, payload_per_work_unit_kb) for h in cluster
        )
        burst_adjusted_utilization = (lam_lb * bf) / max(total_effective_capacity, 1e-12)
        memory_check = self._memory_requirements(
            cluster, rr * bf, latency, parallel, mem
        )
        network_required_mbps = rr * bf * payload * 8.0 / 1000.0 if rr > 0 and payload > 0 else 0.0
        network_capacity_budget_mbps = CPU_TARGET_UTIL * sum(float(h["network_mbps"]) for h in cluster)
        network_ok = network_required_mbps <= network_capacity_budget_mbps
        planning_status = (
            "feasible"
            if burst_adjusted_utilization <= CPU_TARGET_UTIL
            and memory_check["per_node_ok"]
            and memory_check["total_ok"]
            and network_ok
            else "overloaded_at_max_nodes"
        )
        nodes=[]
        for i,h in enumerate(cluster,1):
            nodes.append({
                "node_id":f"pi{i}",
                "model":h["model"],"node_type_id":h["node_type_id"],
                "generation":h["generation"],"ram_gb":h["ram_gb"],
                "cpu":h["cpu"],"cpu_cores":h["cores"],"cpu_ghz":h["ghz"],
                "network_type":h["network_type"],"network_mbps":h["network_mbps"],
                "mu":round(h["mu_model"],3),
                "capacity": self._capacity(h),
                "transfer_time": round(self._transfer_time(h, payload_per_work_unit_kb), 8),
                "effective_capacity": round(self._effective_capacity(h, payload_per_work_unit_kb), 6),
                "role":"worker"
            })

        return {
            "user_request":request,
            "predicted_workload":{
                "task":task,"request_rate_rps":round(rr,3),
                "base_work_factor": base_work_factor,
                "load_scale": round(MODEL2_LOAD_SCALE, 6),
                "normalized_work_factor": round(work_factor, 6),
                "lam_lb": round(lam_lb, 3),
                "payload_kb": round(payload, 3),
                "payload_per_work_unit_kb": round(payload_per_work_unit_kb, 6),
                "memory_per_request_mb": round(mem, 3),
                "load_balancer_transfer_payload_kb": round(payload_per_work_unit_kb, 6),
                "is_bursty":int(is_bursty),"burst_factor":round(bf,3),
                "latency_target_ms":round(latency,3),"parallelism":int(parallel),
                "effective_concurrent_requests": int(effective_concurrency),
                "working_set_mb": round(working_set_mb, 3),
                "deployment_preference":pref,
                "input_provenance":_prov,
                "task_confidence":_conf
            },
            "predicted_cluster":{
                "n": len(nodes),
                "deployment_mode": "single_pi" if len(nodes) == 1 else "cluster",
                "load_balancer_required": len(nodes) > 1,
                "planning_status": planning_status,
                "node_type_counts":{
                    k:sum(1 for n in nodes if n["node_type_id"]==k) for k in self.NODE_TYPES
                },
                "nodes":nodes
            },
            "resource_checks": {
                "effective_concurrent_requests": int(effective_concurrency),
                "working_set_mb": round(working_set_mb, 3),
                "usable_ram_mb": round(memory_check["total_usable_ram_mb"], 3),
                "total_mu": round(total_mu, 6),
                "total_effective_capacity": round(total_effective_capacity, 6),
                "effective_utilization": round(lam_lb / max(total_effective_capacity, 1e-12), 6),
                "per_node_concurrency": int(memory_check["per_node_concurrency"]),
                "per_node_working_set_mb": round(memory_check["per_node_working_set_mb"], 3),
                "memory_feasible": bool(memory_check["per_node_ok"] and memory_check["total_ok"]),
                "network_feasible": bool(network_ok)
            },
            "load_balancer_input":{
                "mu": [n["mu"] for n in nodes],
                "n": len(nodes),
                "lam": round(lam_lb, 3),
                "transfer_time": [n["transfer_time"] for n in nodes],
                "capacity": [n["capacity"] for n in nodes],
                "is_bursty":int(is_bursty),
                "burst_factor": round(bf, 6),
                "payload_per_work_unit_kb": round(payload_per_work_unit_kb, 6)
            }
        }

    def save(self,path):
        joblib.dump({
            "version":self.version,
            "vectorizer":self.vectorizer,
            "task_model":self.task_model,
            "burst_model":self.burst_model,
            "preference_model":self.preference_model,
            "hardware":self.hardware
        },path)

    @classmethod
    def load(cls,path):
        p=joblib.load(path)
        m=cls()
        m.version=p["version"]
        m.vectorizer=p["vectorizer"]
        m.task_model=p["task_model"]
        m.burst_model=p["burst_model"]
        m.preference_model=p["preference_model"]
        m.hardware=p["hardware"]
        return m


def load_jsonl(path):
    out=[]
    with open(path,encoding="utf-8") as f:
        for line in f:
            if line.strip(): out.append(json.loads(line))
    return out
