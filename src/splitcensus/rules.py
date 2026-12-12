"""Pure, unit-tested rules: split roles, entity-column detection, cardinality filters, modality buckets."""
from __future__ import annotations
import re

# ---- split roles --------------------------------------------------------------------------
TRAIN_HEADS = {"train", "training"}
TEST_HEADS = {"test", "testing", "testdev", "testa", "testb"}
VAL_HEADS = {"validation", "valid", "val", "dev", "development", "eval", "evaluation"}

def split_role(name: str) -> str | None:
    """Role of a split from its first token: 'train.clean.100' -> train, 'test_public' -> test,
    'validation_matched' -> validation. Splits such as 'auxiliary_train' or 'full' get no role."""
    head = re.split(r"[._\-\s]+", name.strip().lower())[0]
    if head in TRAIN_HEADS:
        return "train"
    if head in TEST_HEADS:
        return "test"
    if head in VAL_HEADS:
        return "validation"
    return None

# ---- entity column detection --------------------------------------------------------------
# Tier A: a person (or person-like agent) who produces several samples. Core of the census.
PERSON_WORDS = {
    "speaker", "spk", "client", "subject", "participant", "patient", "user", "username", "userid",
    "author", "person", "actor", "reader", "worker", "singer", "narrator", "reviewer", "customer",
    "account", "player", "volunteer", "owner", "signer", "writer", "student", "respondent", "annotatee",
}
# Tier B: a source/document/object group (several samples share one source).
SOURCE_WORDS = {
    "session", "recording", "doc", "document", "docid", "article", "repo", "repository", "project",
    "company", "hospital", "site", "channel", "book", "conversation", "dialogue", "dialog", "thread",
    "paper", "story", "product", "asin", "business", "movie", "passage", "context", "page", "wiki",
    "title", "episode", "podcast", "household", "admission", "hadm", "encounter", "visit", "stay",
    "protein", "pdb", "scaffold", "playlist", "artist", "album", "show", "trajectory",
}
# Only count these when followed by an id-like suffix (image_id, video_id, question_id ...).
SUFFIX_ONLY_WORDS = {"image", "video", "question", "camera", "scene", "molecule", "file", "source", "game", "match"}
ID_SUFFIX = {"id", "ids", "name", "key", "no", "num", "number", "code", "hash"}
NON_ENTITY_WORDS = {
    "id", "idx", "index", "row", "rowid", "key", "uid", "uuid", "guid", "hash", "label", "labels", "class",
    "category", "categories", "intent", "language", "lang", "locale", "split", "gender", "sex", "age",
    "accent", "emotion", "sentiment", "task", "type", "score", "target", "answer", "answers", "text",
    "sentence", "transcription", "audio", "length", "duration", "license", "dialect", "country", "region",
    "level", "difficulty", "tag", "tags", "topic", "subset", "fold", "date", "year", "time", "timestamp",
    "domain", "url", "path", "file", "source", "image", "video", "question",
}
EXACT_EXCLUDE = {"id", "idx", "index", "row_id", "unnamed: 0", "__index_level_0__", "_id", "uid", "uuid",
                 "guid", "key", "sample_id", "example_id", "row_idx", "item_id", "qid", "data_id", "line_id",
                 "utt_id", "utterance_id", "audio_id", "segment_id", "clip_id", "image_path", "file_name",
                 "filename", "path", "file", "audio_path", "url", "image_url", "task_id", "problem_id",
                 "prompt_id", "conversation_hash", "annotator_id", "annotator", "rater_id", "label_id"}
NUMERIC_TYPES = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT")
COMPACT = {"speakerid": ("speaker", "A"), "patientid": ("patient", "A"), "clientid": ("client", "A"),
           "subjectid": ("subject", "A"), "userid": ("user", "A"), "authorid": ("author", "A"),
           "personid": ("person", "A"), "spkid": ("spk", "A"), "readerid": ("reader", "A"),
           "reviewerid": ("reviewer", "A"), "docid": ("doc", "B"), "repoid": ("repo", "B"),
           "projectid": ("project", "B"), "sessionid": ("session", "B"), "articleid": ("article", "B"),
           "productid": ("product", "B"), "imageid": ("image", "B"), "videoid": ("video", "B")}

def tokens(name: str) -> list[str]:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name.strip())
    return [t for t in re.split(r"[^A-Za-z0-9]+", s.lower()) if t]

def entity_match(name: str, dtype: str) -> tuple[str, str] | None:
    """Return (matched_word, tier) if the column name looks like an entity/group id, else None.
    Tier "A" = person-like entity, tier "B" = source/document/object group."""
    low = name.strip().lower()
    if low in EXACT_EXCLUDE:
        return None
    du = dtype.upper()
    if not (du.startswith("VARCHAR") or du in NUMERIC_TYPES):
        return None
    toks = tokens(name)
    if not toks:
        return None
    if len(toks) == 1 and toks[0] in NON_ENTITY_WORDS:
        return None
    joined = "".join(toks)
    if joined in COMPACT:
        return COMPACT[joined]
    has_suffix = len(toks) > 1 and toks[-1] in ID_SUFFIX
    head = toks[:-1] if has_suffix else toks
    # The head noun decides: "speaker_id" -> speaker, "company_sector" -> sector (rejected),
    # "func_path_in_repository" -> path (rejected), "short_book_title" -> title.
    for prep in ("in", "of", "per", "from", "by"):
        if prep in head:
            head = head[: head.index(prep)] or head
    noun = head[-1]
    if noun in PERSON_WORDS:
        return (noun, "A")
    if noun in SOURCE_WORDS:
        return (noun, "B")
    if has_suffix and noun in SUFFIX_ONLY_WORDS:
        return (noun, "B")
    return None

def cardinality_verdict(n_rows: int, n_unique: int, min_unique: int = 5, max_unique_ratio: float = 0.99) -> str:
    """'ok' if the column can be a grouping variable; otherwise the reason it is excluded."""
    if n_rows <= 0 or n_unique <= 0:
        return "empty"
    if n_unique < min_unique:
        return "low_cardinality"
    if n_unique / n_rows > max_unique_ratio:
        return "row_unique"
    return "ok"

# ---- modality / domain buckets -------------------------------------------------------------
MED_WORDS = ("medical", "clinical", "biology", "biomedical", "health", "ecg", "eeg", "emg", "radiology",
             "pathology", "patient", "mimic", "physionet", "chemistry", "protein", "genomic", "dna", "molecul")
CODE_WORDS = ("code", "programming", "software", "github", "repo")

def domain_bucket(tags: list[str], entity_word: str = "") -> str:
    """Coarse domain from Hub tags. Note: the Hub tags many parquet text datasets "modality:tabular",
    so text is checked before tabular."""
    t = [x.lower() for x in (tags or [])]
    joined = " ".join(t)
    tc = [x for x in t if x.startswith(("task_categories:", "task_ids:"))]
    if any(w in joined for w in MED_WORDS) or entity_word in {"patient", "hospital", "admission", "hadm", "encounter", "visit", "stay"}:
        return "medical/biosignal/science"
    if "modality:audio" in t or any(("speech" in x or "audio" in x) for x in tc):
        return "audio/speech"
    if entity_word in {"repo", "repository"} or any(any(w in x for w in CODE_WORDS) for x in tc) or "code" in [x.split(":")[-1] for x in t]:
        return "code/repo"
    if "modality:image" in t or "modality:video" in t or "modality:3d" in t or any(("image" in x or "video" in x or "object-detection" in x or "visual" in x) for x in tc):
        return "vision/video"
    if "modality:text" in t or any(("text" in x or "question-answering" in x or "summarization" in x or "translation" in x) for x in tc):
        return "text/nlp"
    if "modality:tabular" in t or "modality:timeseries" in t:
        return "tabular/timeseries"
    return "other/unknown"

CLOSED_SET_TAGS = ("speaker-identification", "speaker-verification", "speaker-recognition", "authorship",
                   "face-recognition", "person-reidentification", "re-identification", "keyword-spotting")

def closed_set_hint(tags: list[str], entity_col: str, label_like_cols: list[str]) -> str | None:
    """Heuristic flag for intentional closed-set designs, to be confirmed by manual review."""
    t = " ".join((tags or [])).lower()
    for w in CLOSED_SET_TAGS:
        if w in t:
            return f"tag:{w}"
    if entity_col in label_like_cols:
        return "entity_col_is_classlabel"
    return None
