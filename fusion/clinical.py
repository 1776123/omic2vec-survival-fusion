"""Allowlisted clinical fields and source-fitted encoding."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CANCERS, KEYS, keys

CLINICAL_SCHEMA = {
    'age_at_consent': {'column': 'consent/age', 'type': 'numeric',
                       'available_at_collection': True, 'provenance': 'CPTAC MSSM consent demographics'},
    'sex': {'column': 'consent/sex', 'type': 'categorical',
            'available_at_collection': True, 'provenance': 'CPTAC MSSM consent demographics'},
}
TYPES = dict(age_at_consent='numeric', sex='categorical', bmi='numeric',
             prior_cancer='categorical', smoking='categorical', alcohol='categorical',
             stage='categorical', grade='categorical')
HISTORY = ('age_at_consent', 'sex', 'bmi', 'prior_cancer', 'smoking', 'alcohol')
PANELS = {'stage-free': HISTORY, 'stage-grade': (*HISTORY, 'stage', 'grade')}
ALLOWED = {name: spec['type'] for name, spec in CLINICAL_SCHEMA.items()}


def clinical_table(path, schema, labels):
    """Only explicitly mapped baseline age/sex enter X; all other columns ignored."""
    if not schema or not set(schema) <= set(ALLOWED):
        raise ValueError('Only baseline age_at_diagnosis/age_at_consent and sex are permitted in this pilot')
    if {'age_at_diagnosis', 'age_at_consent'} <= set(schema):
        raise ValueError('Use one declared age definition in this pilot')
    columns = []
    for name, spec in schema.items():
        if (spec.get('type') != ALLOWED[name] or spec.get('available_at_collection') is not True
                or not spec.get('provenance', '').strip()):
            raise ValueError(f'{name}: baseline timing, type and provenance required')
        columns.append(spec['column'])
    if len(columns) != len(set(columns)) or set(columns) & set(KEYS):
        raise ValueError('Clinical source columns must be distinct non-key fields')
    forbidden = ('surviv', 'recurr', 'death', 'dead', 'alive', 'vital', 'contact', 'follow',
                 'progress', 'relapse', 'treatment', 'response', 'risk', 'prognos')
    if any(any(word in col.lower() for word in forbidden) for col in columns):
        raise ValueError('Outcome, follow-up or treatment source field prohibited')
    raw = pd.read_csv(path, dtype={'Patient_ID': str})
    if not set(KEYS + columns) <= set(raw):
        raise ValueError('Clinical table missing keys or declared predictor columns')
    if raw[KEYS].isna().any().any() or raw.duplicated(KEYS).any():
        raise ValueError('Clinical table has missing/duplicate patient keys')
    if not set(raw.Cancer_Type) <= set(CANCERS):
        raise ValueError('Clinical table must contain only the six development cancers')
    if not set(keys(labels)) <= set(keys(raw)):
        raise ValueError('Clinical table must cover every benchmark patient; no complete-case selection')
    aligned = raw.set_index(KEYS).loc[pd.MultiIndex.from_frame(labels[KEYS])]
    result = pd.DataFrame(index=np.arange(len(labels)))
    for name, spec in schema.items():
        values = aligned[spec['column']].reset_index(drop=True)
        if spec['type'] == 'numeric':
            # Public CPTAC consent age is privacy top-coded. Use the lower bound;
            # do not invent an exact older age or silently mark it missing.
            if name == 'age_at_consent':
                values = values.replace({'>=90': '90'})
            values = pd.to_numeric(values, errors='raise').astype(float)
            if np.isinf(values).any() or ((values < 0) | (values > 120)).any():
                raise ValueError('Age must be in years in [0,120] or missing')
        else:
            values = values.astype('string').str.strip().str.lower().replace('', pd.NA)
            if not set(values.dropna()) <= {'male', 'female', 'm', 'f'}:
                raise ValueError('Sex must use male/female/m/f or missing')
            values = values.replace({'m': 'male', 'f': 'female'})
        result[name] = values
    return result


def mapped(values, mapping, name):
    unexpected = set(values.dropna()) - set(mapping)
    if unexpected:
        raise ValueError(f'Undeclared {name} values: {sorted(unexpected)}')
    return values.map(mapping).astype('string')


def features(labels, source):
    schema = CLINICAL_SCHEMA
    result = clinical_table(source, schema, labels)
    raw = pd.read_csv(source, dtype={'Patient_ID': str})
    if raw.duplicated(KEYS).any():
        raise ValueError('Duplicate clinical keys')
    raw = raw.set_index(KEYS).loc[pd.MultiIndex.from_frame(labels[KEYS])].reset_index()
    result['stage'] = mapped(raw['baseline/tumor_stage_pathological'], {
        'Stage I':'I', 'Stage II':'II', 'Stage III':'III', 'Stage IV':'IV',
        'Staging is not applicable or unknown':'not_applicable_or_unknown'}, 'stage')
    for name, column in [('bmi', 'medical_history/bmi')]:
        values = pd.to_numeric(raw[column], errors='raise').astype(float)
        if np.isinf(values).any() or (values < 0).any():
            raise ValueError(f'Invalid {name}')
        # Preserve recorded zero tumor size; no undocumented replacement/winsorization.
        result[name] = values
    result['prior_cancer'] = mapped(raw['medical_history/history_of_cancer'],
                                    {'Yes':'yes', 'No':'no', 'Unknown':pd.NA}, 'prior cancer')
    result['smoking'] = mapped(raw['medical_history/tobacco_smoking_history'], {
        'Lifelong non-smoker: Less than 100 cigarettes smoked in lifetime':'never',
        'Current smoker: Includes daily and non-daily smokers':'current',
        'Current reformed smoker within past 15 years':'former',
        'Current reformed smoker, more than 15 years':'former',
        'Current reformed smoker, years unknown':'former',
        'Smoking history not available':pd.NA}, 'smoking')
    result['alcohol'] = mapped(raw['medical_history/alcohol_consumption'], {
        'Lifelong non-drinker':'never',
        'Alcohol consumption equal to or less than 2 drinks per day for men and 1 drink or less per day for women':'lower',
        'Alcohol consumption more than 2 drinks per day for men and more than 1 drink per day for women':'higher',
        'Consumed alcohol in the past, but currently a non-drinker':'former',
        'Alcohol consumption history not available':pd.NA}, 'alcohol')
    return result[[*HISTORY, 'stage']]


def load_grade(labels, source):
    grade_column = 'cptac_path/histologic_grade'
    raw = pd.read_csv(source, dtype={'Patient_ID': str}, usecols=[*KEYS, grade_column])
    grade = raw.set_index(KEYS).loc[pd.MultiIndex.from_frame(labels[KEYS]), grade_column]
    return mapped(grade.reset_index(drop=True), {
        'G1 Well differentiated': 'G1',
        'G2 Moderately differentiated': 'G2',
        'G3 Poorly differentiated': 'G3',
        'G4 Undifferentiated': 'G4',
        'GX Grading is not applicable, cannot be assessed or not specified':
            'not_applicable_or_unknown',
    }, 'grade')


class ClinicalEncoder:
    """Fit medians, categories and scaling on this training subset only."""
    def __init__(self, types=None):
        self.types = ALLOWED if types is None else dict(types)

    def fit(self, frame):
        self.columns_ = list(frame)
        self.numeric_ = [c for c in frame if self.types[c] == 'numeric']
        self.categorical_ = [c for c in frame if self.types[c] == 'categorical']
        self.medians_ = frame[self.numeric_].median().fillna(0.)
        self.onehot_ = None
        if self.categorical_:
            self.onehot_ = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
            self.onehot_.fit(frame[self.categorical_].fillna('missing').astype(str))
        self.scaler_ = StandardScaler().fit(self._encode(frame))
        return self

    def _encode(self, frame):
        if list(frame) != self.columns_:
            raise ValueError('Clinical feature order changed')
        blocks = []
        if self.numeric_:
            numeric = frame[self.numeric_]
            blocks += [numeric.fillna(self.medians_).to_numpy(float), numeric.isna().to_numpy(float)]
        if self.categorical_:
            blocks.append(self.onehot_.transform(frame[self.categorical_].fillna('missing').astype(str)))
        return np.concatenate(blocks, axis=1)

    def transform(self, frame):
        return self.scaler_.transform(self._encode(frame))
