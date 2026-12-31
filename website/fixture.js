/** Extract only the reviewed synthetic pair. No general CSV ingestion or remote input. */
import { createHash } from 'node:crypto';

export const revision = '9ccd8334b3443df8429e9b26b20d44ffd8f94d6c';
export const file = 'Stacking/Cache_Results/Cache-Probe_Results_Run_1.csv';
export const digest = 'c3e27afc06bf0efa189290390f1bb2719bbb9d127096d8e8a438e3a12519330d';

// Exact synthetic example under the repository license. The build verifies this small snapshot offline.
const snapshot = `dataset,model_name,model,classifier_type,feature_set,execution_mode,accuracy,weighted_f1_score,experiment_run,experiment_mode,augmentation_ratio,data_source,hyperparameter_mode,n_features,n_samples_train,n_samples_test,attack_types_combined,features_list,hyperparameters,seed,cv_method,task,evaluation_population
Synthetic,Probe,Tree,Individual,Custom subset,separate_files,0.5,0.5,1,original_only,0,Original,default,2,100,40,"[""normal"",""attack""]","[""x"",""y""]",{},5,split,binary,real_validation
Synthetic,Probe,Tree,Individual,Custom subset,separate_files,0.625,,1,original_training_augmented_training,0.37,TrainingAugmented@37%,default,2,137,40,"[""normal"",""attack""]","[""x"",""y""]",{},5,split,binary,real_validation
Synthetic,Probe,Tree,Individual,Custom subset,separate_files,0.5,0.5,1,original_only,0,Original,default,2,100,40,"[""normal"",""attack""]","[""x"",""y""]",{},5,split,binary,real_validation
`;

/** Convert a blank score to null and preserve real zero. Reject malformed or out-of-range proportions. */
export function score(value) {
  if (value === '') return null;
  if (!/^(?:0(?:\.\d+)?|1(?:\.0+)?)$/.test(value)) throw new Error('Invalid proportion');
  return Number(value);
}

/** Group byte-identical records by first appearance. Return source line numbers and reported sample counts. */
export function observations(csv = snapshot) {
  if (createHash('sha256').update(csv).digest('hex') !== digest) throw new Error('Synthetic fixture drift');
  const [header, ...rows] = csv.trimEnd().split('\n');
  const columns = header.split(',');
  const groups = new Map();
  for (const [index, row] of rows.entries()) {
    if (!groups.has(row)) {
      // Only the first 16 fields are unquoted in this exact schema. Never split the quoted lists.
      const fields = row.split(',', 16);
      const ratio = Number(fields[columns.indexOf('augmentation_ratio')]);
      groups.set(row, {
        id: ratio === 0 ? 'original' : 'augmented',
        ratio,
        train: Number(fields[columns.indexOf('n_samples_train')]),
        test: Number(fields[columns.indexOf('n_samples_test')]),
        accuracy: score(fields[columns.indexOf('accuracy')]),
        f1: score(fields[columns.indexOf('weighted_f1_score')]),
        lines: [],
      });
    }
    groups.get(row).lines.push(index + 2);
  }
  return [...groups.values()];
}
