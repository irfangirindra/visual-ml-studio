// Local reference only. No dataset values enter the guide.
const topics={
 workflow:['Workflow','Choose a stage to edit its settings.','Enable imputation in Prepare to fill missing inputs.','Changing settings invalidates results. Run again.'],
 data:['Data explorer','Check types, gaps and distributions before modeling.','Check whether a blank spend field means zero or unknown.','Exploration includes the full source. Use training evidence to select inputs.'],
 lab:['Experiment Lab','Rank candidates using shared validation folds within training data.','Compare churn models by macro recall if each class matters equally.','Small score differences can reflect fold variation. Keep the final test separate.'],
 results:['Results','Read holdout metrics alongside baseline and class counts. Cluster scores use fitted data.','Check missed cancellations and false alerts before sharing a report.','Do not repeatedly tune on the holdout.'],
 predict:['Predict','Score new rows or edit inputs with the fitted model.','Compare a customer’s score at two usage levels.','A what-if change does not establish cause. Avoid unrealistic inputs.'],
 project:['Project','Save applied settings and recent aggregate history.','Reload the same sales CSV in its original order, restore the project and run again.','Files exclude rows and fitted models but may contain sensitive labels and filters.'],
 dataset:['Dataset','Load a CSV with one observation per row and unique headers.','Use one row per subscription at the decision date.','Check that every input was available at that time.'],
 eda:['Auto EDA','Profile original columns before cleaning.','Find duplicate invoice rows and unusual amounts.','Outlier flags alone do not justify deletion.'],
 cleaner:['Data cleaning','Preview deterministic filters and conversions before applying.','Trim region names to combine accidental whitespace variants.','A filter keeps matching rows. Check losses and newly missing values.'],
 drop_duplicates:['Remove duplicates','Remove exact duplicate records before splitting.','Remove a duplicated import of the same invoice.','Identical purchases may be legitimate repeat events.'],
 select_features:['Select features','Choose which fields the estimator can use. Review flags on training data.','Exclude a refund date when predicting refund requests.','Empty selection uses defaults. Flags are prompts, not automatic removal rules.'],
 impute:['Impute nulls','Learn replacements from each training fold.','Use the median for missing spending when large orders skew the mean.','Missing and zero can have different business meanings.'],
 encode:['One-hot encode','Represent categories as indicator columns learned in training.','Give each sales channel its own indicator.','Avoid unique IDs. Unseen categories have no matching indicator.'],
 scale:['Scale features','Put numeric fields on comparable scales, especially for distances.','Scale income and tenure before customer segmentation.','Scaling does not fix data errors.'],
 split:['Train / test split','Reserve unseen data. Use groups for repeated entities or time for future decisions.','Keep every invoice from a customer on one side when predicting new customers.','A time split alone may repeat customers across dates.'],
 balance:['Balance classes','Give rare classes more weight during fitting.','Test whether balancing catches more fraud at acceptable review volume.','More recall can mean more false alarms. Scores may need calibration.'],
 model:['ML model','Choose classification for labels, regression for amounts or clustering for groups.','Predict churn, estimate spend or segment buyers.','Exclude the outcome from inputs. Choose a model topic below for details.'],
 evaluate:['Evaluate','Measure a fitted pipeline on its reserved test set. Optional CV uses training folds.','Choose a churn cutoff in Threshold Lab using validation predictions.','An expensive missed case may justify more alerts. Avoid picking the cutoff on test results.'],
 stability:['Feature stability','KS compares numeric distributions. Total variation compares category shares. Zero means matching distributions, one means maximum separation.','A new sales channel changes the mix. With recent labels compare frozen-model permutation scores to see whether reliance also changed.','A review flag does not prove lost usefulness. Check sampling variation, correlated inputs and label quality.'],
 threshold:['Decision threshold','Flag scores at or above the cutoff for the chosen positive class.','Lower the cutoff to catch more churn risk if outreach is inexpensive.','FP and FN costs compare decisions, not training weights. Scores are not necessarily calibrated.'],
 review:['Feature review','Inspect training-only quality and leakage warnings before selecting fields.','Investigate an almost unique customer reference.','High correlation does not identify which input to remove.'],
 accuracy:['Accuracy and balanced accuracy','Accuracy counts all correct predictions. Balanced accuracy averages recall across classes.','Predicting no fraud can score 99% accuracy with 1% fraud and still miss every case.','Compare both to class counts and a majority baseline.'],
 precision:['Precision and recall','Precision is the share of alerts that are correct. Recall is the share of actual cases detected. Macro averages classes equally. Weighted averages by support.','Catching 8 of 10 fraud cases in 20 alerts gives 80% recall and 40% precision.','Weighted recall equals accuracy for single-label tasks. Inspect minority results separately.'],
 f1:['F1 and support','F1 is the harmonic mean of precision and recall. Support counts actual cases.','Compare retention alerts when both misses and wasted calls matter.','Weighted F1 can hide poor rare-class performance.'],
 ranking:['ROC AUC and average precision','ROC AUC measures ranking across positive-negative pairs. Average precision summarizes precision as recall increases.','Compare lead ranking with the positive rate as context for average precision.','Neither metric selects a business cutoff.'],
 errors:['MAE, RMSE and R²','MAE averages absolute errors. RMSE emphasizes large misses. R² compares squared errors to predicting the evaluation mean.','For delivery forecasts, MAE of 2 days means an average absolute miss of 2 days.','Lower MAE and RMSE are better. R² can be negative.'],
 clusters:['Cluster scores','Higher silhouette and lower Davies–Bouldin suggest better geometric separation.','Inspect whether segments differ in repeat purchases.','Good separation does not guarantee actionable segments.'],
 importance:['Permutation importance','Shuffle one field and measure accuracy loss or MAE increase. Larger positive values indicate more reliance.','Check whether scrambling tenure hurts churn predictions.','Negative values can reflect noise. Correlated fields can mask reliance. Avoid causal claims.']
};
const families={
 logistic:['Logistic regression','A linear classifier on log odds. Good first baseline for churn.','It may miss interactions. Larger C weakens regularization.'],
 linear:['Linear regression','Estimate a numeric outcome such as weekly spend with additive effects.','Extrapolation can produce unrealistic amounts.'],
 ridge:['Ridge','Shrink linear coefficients when sales predictors overlap.','Large alpha can suppress useful signal.'],
 tree:['Decision tree','Split records into rules for nonlinear risk or spend patterns.','Deep trees can memorize training cases.'],
 rf:['Random forest','Average many randomized trees for complex patterns in customer data.','More trees increase cost and cannot correct leakage.'],
 gb:['Gradient boosting','Build trees sequentially to improve predictions such as demand forecasts.','Too many deep trees can overfit.'],
 knn:['Nearest neighbors','Use nearby examples for similar customers.','Scale numeric inputs. Many dimensions weaken distance comparisons.'],
 svc:['Support vector classifier','Separate groups with a flexible boundary, for example late versus on-time delivery.','Scale inputs. Structured splits disable probability calibration here.'],
 svr:['Support vector regression','Fit a nonlinear numeric relationship such as order value.','Scale inputs and check sensitivity to C.'],
 naive_bayes:['Gaussian naive Bayes','Use a fast class baseline for continuous measurements such as equipment readings.','Correlated sensors can violate conditional independence.'],
 kmeans:['K-means','Group customers around a chosen number of centers.','Scale features and check sensitivity to outliers.'],
 dbscan:['DBSCAN','Find dense groups and label isolated observations as noise.','Scale inputs. Noise is not proof of fraud.'],
 agglomerative:['Agglomerative clustering','Merge similar stores into larger segments.','Distances depend on scale and large datasets can be expensive.']
};
for(const [id,[name,use,avoid]] of Object.entries(families))topics[id]=[name,use,'',avoid];
function infoButton(key,name){
 const b=document.createElement('button');b.type='button';b.className='infoBtn';b.textContent='i';
 b.title=topics[key]?.[1]||'Help for '+name;
 b.setAttribute('aria-label','Help for '+name);b.onclick=()=>guide(key);return b
}
function addNodeHelp(n){
 const help=infoButton(n.type,TYPES[n.type].name);
 if(stage==='prepare')$('edit-'+n.type).after(help);
 else $('inspect').querySelector('h3').firstChild.after(help);
 if(n.type==='model'){
  const id=n.params.algorithm.replace(/_(classifier|regressor)$/,'');
  $('setting-algorithm').after(infoButton(id,'selected algorithm'))
 }
}
function guide(key){
 key=key||document.querySelector('.tab-panel:not(.hidden)')?.id;
 if(key==='workflow'&&stage!=='prepare')key=stage;
 const dlg=document.createElement('dialog');
 dlg.className='stability guide';dlg.setAttribute('aria-label','Studio help');
 dlg.innerHTML='<div class="labhead"><strong>Studio help</strong><button class="btn">Close</button></div><label>Topic<select></select></label><article aria-live="polite"></article>';
 const select=dlg.querySelector('select');
 for(const [id,[title]] of Object.entries(topics))select.add(new Option(title,id));
 select.value=topics[key]?key:'workflow';
 select.onchange=()=>{
  const [title,use,example,warning]=topics[select.value];
  dlg.querySelector('article').innerHTML='<h2>'+esc(title)+'</h2><p>'+esc(use)+'</p>'+(example?'<strong>Example</strong><p>'+esc(example)+'</p>':'')+'<strong>Watch for</strong><p>'+esc(warning)+'</p>'
 };
 select.onchange();dlg.querySelector('button').onclick=()=>dlg.close();dlg.onclose=()=>dlg.remove();
 document.body.append(dlg);dlg.showModal();select.focus()
}
