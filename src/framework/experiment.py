import importlib
import time
from collections import defaultdict

import cpuinfo
import GPUtil
import numpy as np
import psutil
import yaml

from .dataloader.dataloader import load, preprocess, split
from .evaluator.metric2class import metric2class
from .execution_cache import ExecutionCache, model_fingerprint, run_fingerprint
from .recommender.model2class import model2class
from .reporter.report import ExecutionTimesReporter, Reporter


def _load_model_class(name):
    # relative path from root
    module_name = f'framework.recommender.models.{model2class[name]["submodule"]}'
    class_name = model2class[name]['class']
    return module_name, class_name

def _load_metric_class(name):
    # relative path from root
    module_name = f'framework.evaluator.{metric2class[name]["submodule"]}'
    class_name = metric2class[name]['class']
    return module_name, class_name

def run(config_path):
    config = None
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    experiment = config['experiment']

    G = load(**experiment['dataset'])
    if "preprocess" in experiment:
        preprocess(G, experiment['preprocess'])
    print(f'Final graph: {G.info()}')

    # Extracting evaluation metrics
    evaluation_config = experiment['evaluation']
    eval_metrics = []
    for metric in evaluation_config['metrics']:
        module_name, class_name = _load_metric_class(metric)
        metric_class = getattr(importlib.import_module(module_name), class_name)
        k = evaluation_config['k']
        relevance_threshold = evaluation_config['relevance_threshold']
        metric_instance = metric_class(k, relevance_threshold)
        eval_metrics.append(metric_instance)

    # Optional disk cache of the (model, fold) results: when the report block
    # configures an execution_cache file, every completed result is persisted
    # right after it is produced, and a re-run of the same configuration reuses
    # the stored results instead of retraining -- so an experiment interrupted
    # by a crash or a manual stop continues from where it stopped.
    # See execution_cache.py for the on-disk format and the validation rules.
    execution_cache = None
    execution_cache_config = experiment['report'].get('execution_cache') or {}
    cache_file = execution_cache_config.get('file')
    if cache_file:
        execution_cache = ExecutionCache(cache_file, run_fingerprint(experiment))

    # Loop over dataset (specially if its a k-fold split)
    model_metrics = defaultdict(list)
    model_execution_times = defaultdict(list)
    metric_names = [metric.name() for metric in eval_metrics]
    for fold, dataset in enumerate(split(G, **experiment['split'])):
        print(f'{fold+1}-Fold: evaluating model ...')
        print(G.info()) 

        for model_config in experiment['models']:
            start_time = time.time()
            # Loading model dinamically 
            module_name, class_name = _load_model_class(model_config['name'])
            model = getattr(importlib.import_module(module_name), class_name)
            model = model(model_config['config'], **model_config['parameters'])

            # Reuse the cached result for this (model, fold) pair when the
            # execution cache holds one; the cached execution time is the
            # original one, measured when the model really ran.
            cached_result = None
            if execution_cache is not None:
                cached_result = execution_cache.get(
                    model_fingerprint(model_config), fold + 1, metric_names)
            if cached_result is not None:
                metric_vals, execution_time = cached_result
                print(f'Resuming {model.name()} (fold {fold + 1}) from execution cache')
            else:
                # Training model
                G_train, ratings_train = dataset.get_train_data()
                print(f'Training model: {model.name()}...')

                model.train(G_train, ratings_train)
                # Getting recomendations
                # From this data I can evaluate the result for validation and test data
                recs = model.get_recommendations(k=k)

                ratings_test = dataset.get_test_data()

                execution_time = time.time() - start_time

                metric_vals = []
                for metric in eval_metrics:
                    metric_val = metric.eval(ratings_test, recs) 
                    print(f'{metric.name()}: {metric_val}')
                    metric_vals.append(metric_val)

                if execution_cache is not None:
                    execution_cache.put(
                        model_fingerprint(model_config), fold + 1,
                        model.name(), metric_names, metric_vals, execution_time)

            model_execution_times[model.name()].append(execution_time)

            print(f'Execution time: {model_execution_times[model.name()][-1]}s')

            model_metrics[model.name()].append(metric_vals) 
        
        print('----'*20)


    print('Metrics final result')
    for model, metrics in model_metrics.items():
        print(f'{model}')
        metrics_mean = np.array(metrics).mean(axis=0)
        metrics_std = np.array(metrics).std(axis=0)
        for idx, (metric_mean, metric_std) in enumerate(zip(metrics_mean, metrics_std)):
            print(f'\t{eval_metrics[idx].name()} mean: {metric_mean} +- {metric_std}')
    print()
    print('Execution times final result')
    for model, execution_times in model_execution_times.items():
        print(f'model: {model}; CPU: {cpuinfo.get_cpu_info()["brand_raw"]}; RAM: {round(psutil.virtual_memory().total/(1024**3))}GB; GPUs: {[gpu.name for gpu in GPUtil.getGPUs()]}')
        execution_times_mean = np.array(execution_times).mean(axis=0)
        execution_times_std = np.array(execution_times).std(axis=0)
        print(f'\tmean: {execution_times_mean}s +- {execution_times_std}s')    

    reporter = Reporter(experiment['report']['file'], eval_metrics)
    reporter.report(model_metrics)

    if 'execution_times' in experiment['report']:
        et_reporter = ExecutionTimesReporter(experiment['report']['execution_times']['file'])
        et_reporter.report(model_execution_times)
