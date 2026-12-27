"""Before the test opens: recompute every decision from the written table and compare it with the lock."""
import argparse
import json

from common import Study, StudyStop
import locking

ROLE = "eligible_qualification"
parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
study = Study(parser.parse_args().config)
ids = study.ids(ROLE)
observed, names = locking.arrays_from_table(study.guard.load_records(study.results / "qualification" / "observations.csv"))
if names != ids:
    raise StudyStop("the table does not list the qualification images in order")
representatives = study.representatives(ids, ROLE)
again = locking.all_decisions(study.settings, study.evaluation, observed, ids,
                              study.read_json(study.development / "frozen_decisions.json"), representatives,
                              study.representatives_095(representatives, ROLE))
if json.loads(json.dumps(again)) != study.read_json(study.results / "locked_decisions.json"):
    raise StudyStop("the locked decisions do not follow from the qualification table")
print("the lock follows from the table")
