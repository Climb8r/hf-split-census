import pytest
from splitcensus.rules import split_role, entity_match, cardinality_verdict, domain_bucket, closed_set_hint

@pytest.mark.parametrize("name,role", [
    ("train", "train"), ("train.clean.100", "train"), ("training", "train"), ("train_sft", "train"),
    ("test", "test"), ("test.clean", "test"), ("testB", "test"), ("test_public", "test"),
    ("validation", "validation"), ("validation_matched", "validation"), ("dev", "validation"), ("val", "validation"),
    ("auxiliary_train", None), ("full", None), ("preview", None), ("contest", None), ("trainer", None),
])
def test_split_role(name, role):
    assert split_role(name) == role

@pytest.mark.parametrize("col,dtype,expected", [
    ("speaker_id", "VARCHAR", ("speaker", "A")), ("client_id", "VARCHAR", ("client", "A")),
    ("PatientID", "VARCHAR", ("patient", "A")), ("userId", "BIGINT", ("user", "A")),
    ("speaker", "VARCHAR", ("speaker", "A")), ("subject_id", "INTEGER", ("subject", "A")),
    ("repo_name", "VARCHAR", ("repo", "B")), ("repository_name", "VARCHAR", ("repository", "B")),
    ("doc_id", "VARCHAR", ("doc", "B")), ("title", "VARCHAR", ("title", "B")),
    ("image_id", "BIGINT", ("image", "B")), ("short_book_title", "VARCHAR", ("title", "B")),
])
def test_entity_positive(col, dtype, expected):
    assert entity_match(col, dtype) == expected

@pytest.mark.parametrize("col,dtype", [
    ("id", "BIGINT"), ("idx", "INTEGER"), ("index", "BIGINT"), ("row_id", "VARCHAR"), ("Unnamed: 0", "BIGINT"),
    ("__index_level_0__", "BIGINT"), ("label", "BIGINT"), ("class", "VARCHAR"), ("category", "VARCHAR"),
    ("intent", "VARCHAR"), ("language", "VARCHAR"), ("locale", "VARCHAR"), ("gender", "VARCHAR"), ("age", "INTEGER"),
    ("split", "VARCHAR"), ("image", "STRUCT(bytes BLOB, path VARCHAR)"), ("audio", "STRUCT(bytes BLOB, path VARCHAR)"),
    ("speaker_id", "DOUBLE"), ("company_sector", "VARCHAR"), ("session_date", "VARCHAR"), ("page_average_lid", "VARCHAR"),
    ("func_path_in_repository", "VARCHAR"), ("annotator_id", "VARCHAR"), ("utterance_id", "VARCHAR"),
    ("source", "VARCHAR"), ("image", "VARCHAR"), ("question", "VARCHAR"), ("file_name", "VARCHAR"),
    ("speakers", "VARCHAR[]"),
])
def test_entity_negative(col, dtype):
    assert entity_match(col, dtype) is None

def test_cardinality():
    assert cardinality_verdict(1000, 3) == "low_cardinality"
    assert cardinality_verdict(1000, 1000) == "row_unique"
    assert cardinality_verdict(1000, 995) == "row_unique"
    assert cardinality_verdict(1000, 200) == "ok"
    assert cardinality_verdict(0, 0) == "empty"

def test_domain_bucket():
    assert domain_bucket(["modality:audio", "task_categories:automatic-speech-recognition"]) == "audio/speech"
    assert domain_bucket(["task_categories:image-classification", "modality:image"]) == "vision/video"
    assert domain_bucket(["modality:text", "task_categories:text-classification"]) == "text/nlp"
    assert domain_bucket(["modality:text", "medical"]) == "medical/biosignal/science"
    assert domain_bucket(["modality:text"], entity_word="repo") == "code/repo"

def test_closed_set_hint():
    assert closed_set_hint(["task_ids:speaker-identification"], "speaker_id", []) == "tag:speaker-identification"
    assert closed_set_hint(["modality:audio"], "speaker_id", ["speaker_id"]) == "entity_col_is_classlabel"
    assert closed_set_hint(["modality:audio"], "speaker_id", []) is None
