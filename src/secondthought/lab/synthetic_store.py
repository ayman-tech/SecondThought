"""Single durable response store; run JSONL files are reproducible pipeline exports."""
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import sqlite3
import tempfile

from .synthetic import load_plan, read_jsonl, parse_contrast


class ResponseStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY, manifest TEXT NOT NULL, requests TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS response_attempts (
                    experiment_id TEXT NOT NULL REFERENCES experiments(id),
                    request_id TEXT NOT NULL, record TEXT NOT NULL,
                    UNIQUE (experiment_id, request_id, record)
                );
                CREATE TABLE IF NOT EXISTS responses (
                    experiment_id TEXT NOT NULL REFERENCES experiments(id),
                    request_id TEXT NOT NULL, record TEXT NOT NULL,
                    PRIMARY KEY (experiment_id, request_id)
                );
            ''')

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:
                yield db
        finally:
            db.close()

    def register(self, run):
        manifest, requests = load_plan(run)
        with self.connection() as db:
            previous = db.execute('SELECT manifest, requests FROM experiments WHERE id=?',
                                  (manifest['experiment_id'],)).fetchone()
            if previous:
                if (json.loads(previous[0])['configuration'] != manifest['configuration']
                        or json.loads(previous[1]) != requests):
                    raise ValueError('Stored experiment plan differs; use a new experiment version.')
            else:
                db.execute('INSERT INTO experiments VALUES (?, ?, ?)',
                           (manifest['experiment_id'], json.dumps(manifest), json.dumps(requests)))
        return manifest, requests

    def append(self, experiment_id, records, *, retry_errors=False):
        """One transaction. Identical reimports are harmless; conflicts never overwrite."""
        with self.connection() as db:
            plan = db.execute('SELECT requests FROM experiments WHERE id=?', (experiment_id,)).fetchone()
            if not plan:
                raise ValueError('Register the experiment before storing responses.')
            jobs = {r['request_id'] for r in json.loads(plan[0])}
            for record in records:
                request_id = record.get('request_id')
                if record.get('experiment_id') != experiment_id or request_id not in jobs:
                    raise ValueError('Response is not bound to the registered experiment.')
                prior = db.execute('SELECT record FROM responses WHERE experiment_id=? AND request_id=?',
                                   (experiment_id, request_id)).fetchone()
                if prior and json.loads(prior[0]) != record:
                    archived = db.execute('SELECT record FROM response_attempts WHERE experiment_id=? AND request_id=?',
                                          (experiment_id, request_id)).fetchall()
                    if any(json.loads(row[0]) == record for row in archived):
                        continue  # A stale compatibility export must not undo a successful retry.
                    if retry_errors and json.loads(prior[0]).get('status') == 'error':
                        db.execute('INSERT OR IGNORE INTO response_attempts VALUES (?, ?, ?)',
                                   (experiment_id, request_id, prior[0]))
                        db.execute('UPDATE responses SET record=? WHERE experiment_id=? AND request_id=?',
                                   (json.dumps(record, ensure_ascii=False), experiment_id, request_id))
                        continue
                    raise ValueError('Conflicting response already stored; use a new experiment version, never overwrite history.')
                if not prior:
                    db.execute('INSERT INTO responses VALUES (?, ?, ?)',
                               (experiment_id, request_id, json.dumps(record, ensure_ascii=False)))

    def records(self, experiment_id):
        with self.connection() as db:
            rows = db.execute('SELECT record FROM responses WHERE experiment_id=? ORDER BY rowid',
                              (experiment_id,)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def export_pairs(self):
        """Human-readable view of every response; preserves experiment boundaries."""
        path = self.path.parent / 'pairs.csv'
        fields = ['experiment_id', 'request_id', 'feature_version', 'scenario_id', 'family',
                  'split', 'original_message', 'low', 'high', 'teacher_model',
                  'generation_status', 'parse_status', 'review_status']
        with self.connection() as db:
            stored = db.execute('SELECT e.manifest, e.requests, r.record FROM responses r '
                                'JOIN experiments e ON r.experiment_id=e.id ORDER BY r.rowid').fetchall()
        fd, temporary = tempfile.mkstemp(prefix='pairs-', suffix='.csv', dir=path.parent)
        try:
            with os.fdopen(fd, 'w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for manifest_text, request_text, record_text in stored:
                    manifest, record = json.loads(manifest_text), json.loads(record_text)
                    job = next(r for r in json.loads(request_text) if r['request_id'] == record['request_id'])
                    scenario = next(s for s in manifest['configuration']['scenarios'] if s['id'] == job['scenario_id'])
                    try:
                        original = json.loads(scenario['context']).get('original_message', '')
                    except (ValueError, AttributeError):
                        original = ''
                    low = high = ''
                    status = 'not_generated'
                    if record.get('status') == 'generated':
                        try:
                            pair = parse_contrast(record['output'])
                            low, high, status = pair.low, pair.high, 'parsed'
                        except (ValueError, TypeError, KeyError):
                            status = 'invalid_output'
                    writer.writerow(dict(experiment_id=record['experiment_id'], request_id=record['request_id'],
                        feature_version=manifest['configuration']['feature']['version'], scenario_id=job['scenario_id'],
                        family=job['family'], split=job['split'], original_message=original, low=low, high=high,
                        teacher_model=record.get('actual_model') or record.get('teacher', {}).get('model', ''),
                        generation_status=record.get('status', ''), parse_status=status,
                        review_status='not_assessed_by_storage'))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return path

    def import_run(self, run):
        manifest, _ = self.register(run)
        path = Path(run) / 'responses.jsonl'
        if path.exists():
            self.append(manifest['experiment_id'], read_jsonl(path))
        return manifest['experiment_id']

    def export_run(self, run):
        """Atomic local snapshot for existing review/extraction code. DB is authoritative."""
        manifest, _ = self.register(run)
        records = self.records(manifest['experiment_id'])
        path = Path(run) / 'responses.jsonl'
        # Keep unchanged historical file bytes: existing prepared datasets fingerprint them.
        if path.exists():
            current = read_jsonl(path)
            if (len(current) == len(records)
                    and {r['request_id']:r for r in current} == {r['request_id']:r for r in records}):
                return path
        fd, temporary = tempfile.mkstemp(prefix='responses-', suffix='.jsonl', dir=path.parent)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                for row in records:
                    stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return path


def sync_empathy_store(root):
    """Import old empathy runs without deleting originals or mixing their datasets."""
    root = Path(root)
    store = ResponseStore(root/'empathy'/'responses.sqlite3')
    experiments = []
    for run in sorted(root.glob('empathy-*')):
        if not (run/'plan.json').exists():
            continue
        manifest, _ = load_plan(run)
        if manifest['configuration']['feature']['id'] != 'empathy':
            continue
        experiment_id = store.import_run(run)
        store.export_run(run)
        experiments.append(experiment_id)
    pairs = store.export_pairs()
    return dict(path=str(store.path), pairs_csv=str(pairs), experiments=len(set(experiments)),
                responses=sum(len(store.records(key)) for key in set(experiments)))
