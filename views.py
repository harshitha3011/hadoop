from django.shortcuts import render, redirect
from userapp.models import User
from adminapp.models import Dataset
import pandas as pd
from django.contrib import messages
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.tree import DecisionTreeClassifier 
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
import math
import pickle
import numpy as np
from datetime import datetime, timedelta
import logging
import os

# Set up logging
logger = logging.getLogger(__name__)

def generate_hadoop_log_dataset(num_records=10000):
    """Generate synthetic Hadoop log dataset for security prediction"""
    
    # Base parameters
    protocols = ['tcp', 'udp', 'icmp']
    services = ['http', 'ftp', 'ssh', 'dns', 'smtp', 'ntp_u', 'eco_i', 'domain_u']
    flags = ['SF', 'S0', 'S1', 'REJ', 'OTH']
    attack_types = ['normal', 'dos', 'probe', 'r2l', 'u2r', 'brute_force', 'data_theft']
    operations = ['READ', 'WRITE', 'DELETE', 'COPY', 'REPLICATE', 'AUTHENTICATE']
    users = ['authenticated', 'unknown', 'suspicious']
    
    data = []
    base_time = datetime(2024, 1, 15, 10, 30, 0)
    
    for i in range(num_records):
        # Timestamp with some randomness
        timestamp = base_time + timedelta(seconds=i*2 + np.random.randint(-1, 2))
        
        # Network features
        protocol = np.random.choice(protocols)
        service = np.random.choice(services)
        flag = np.random.choice(flags)
        src_bytes = np.random.randint(0, 10000)
        dst_bytes = np.random.randint(0, 10000)
        logged_in = np.random.choice([0, 1], p=[0.2, 0.8])
        count = np.random.randint(1, 100)
        srv_count = np.random.randint(1, 50)
        
        # Hadoop-specific features
        diff_srv_rate = np.random.uniform(0, 1)
        dst_host_same_src_port_rate = np.random.uniform(0, 0.2)
        dst_host_srv_diff_host_rate = np.random.uniform(0, 1)
        dst_host_count = np.random.randint(1, 255)
        resource_usage = np.random.uniform(10, 95)
        error_count = np.random.poisson(0.5)
        user_type = np.random.choice(users, p=[0.7, 0.25, 0.05])
        operation = np.random.choice(operations)
        response_time = np.random.uniform(50, 1000)
        
        # Determine attack type based on patterns
        if (error_count > 10 or resource_usage > 85 or 
            user_type == 'suspicious' or response_time > 800):
            attack_type = np.random.choice(attack_types[1:])  # Exclude normal
        else:
            attack_type = 'normal'
        
        record = {
            'timestamp': timestamp,
            'protocol_type': protocol,
            'service': service,
            'flag': flag,
            'src_bytes': src_bytes,
            'dst_bytes': dst_bytes,
            'logged_in': logged_in,
            'count': count,
            'srv_count': srv_count,
            'diff_srv_rate': round(diff_srv_rate, 2),
            'dst_host_same_src_port_rate': round(dst_host_same_src_port_rate, 2),
            'dst_host_srv_diff_host_rate': round(dst_host_srv_diff_host_rate, 2),
            'dst_host_count': dst_host_count,
            'resource_usage': round(resource_usage, 1),
            'error_count': error_count,
            'user_type': user_type,
            'operation_type': operation,
            'response_time': round(response_time, 1),
            'Attack Type': attack_type
        }
        
        data.append(record)
    
    return pd.DataFrame(data)

def index(request):
    t_users = User.objects.all()
    a_users = User.objects.filter(status="Accepted")
    p_users = User.objects.filter(status="Verified")
    context = {
        't_users': len(t_users),
        'a_users': len(a_users),
        'p_users': len(p_users),
    }
    return render(request, 'admin/index.html', context)

def all_users(request):
    user = User.objects.filter(status="Accepted")
    context = {
        'user': user,
    }
    return render(request, 'admin/all-users.html', context)

def attacks_analysis(request):
    datasets = Dataset.objects.all()
    data_list = []
    for dataset in datasets:
        try:
            # Read CSV file from the Dataset model
            df = pd.read_csv(dataset.file.path)
            attack_counts = df['Attack Type'].value_counts()
            
            # Get all possible attack types from the dataset
            all_attack_types = ['normal', 'dos', 'probe', 'r2l', 'u2r', 'brute_force', 'data_theft']
            
            attack_data = {'title': dataset.title}
            for attack_type in all_attack_types:
                attack_data[attack_type] = attack_counts.get(attack_type, 0)
            
            data_list.append(attack_data)
            
        except Exception as e:
            logger.error(f"Error processing dataset {dataset.title}: {str(e)}")
            messages.error(request, f"Error processing dataset {dataset.title}")

    return render(request, 'admin/attacks-analysis.html', {'data_list': data_list})

def upload_dataset(request):
    if request.method == 'POST':
        csv_file = request.FILES.get('file') 
        if csv_file:
            try:
                # Validate the CSV structure by reading it
                df = pd.read_csv(csv_file)
                required_columns = ['protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 
                                  'logged_in', 'count', 'srv_count', 'diff_srv_rate', 
                                  'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
                                  'dst_host_count', 'resource_usage', 'error_count', 'user_type',
                                  'operation_type', 'response_time', 'Attack Type']
                
                missing_columns = [col for col in required_columns if col not in df.columns]
                if missing_columns:
                    messages.error(request, f"Missing required columns: {', '.join(missing_columns)}")
                    return redirect('upload_dataset')
                
                # Save the dataset
                dataset = Dataset(title=csv_file.name, file=csv_file)
                dataset.save()
                messages.success(request, "Dataset uploaded successfully!")
                return redirect('view_dataset')
                
            except Exception as e:
                logger.error(f"Error uploading dataset: {str(e)}")
                messages.error(request, f"Error uploading dataset: {str(e)}")
                return redirect('upload_dataset')
        else:
            messages.error(request, "Please select a file to upload")
    
    return render(request, 'admin/upload-dataset.html')

def view_dataset(request):
    datasets = Dataset.objects.all()
    data_list = []
    
    for dataset in datasets:
        try:
            # Read CSV file from the Dataset model
            df = pd.read_csv(dataset.file.path)
            df_preview = df.head(100)  # Show first 100 records for performance
            data = df_preview.to_html(classes='table table-striped table-bordered', index=False)
            data_list.append({
                'title': dataset.title,
                'data': data,
                'records_count': len(df),
                'columns': list(df.columns),
                'uploaded_at': dataset.uploaded_at
            })
        except Exception as e:
            logger.error(f"Error reading dataset {dataset.title}: {str(e)}")
            data_list.append({
                'title': dataset.title,
                'data': f"<p class='text-danger'>Error reading file: {str(e)}</p>",
                'records_count': 0,
                'columns': [],
                'uploaded_at': dataset.uploaded_at
            })
    
    return render(request, 'admin/view-dataset.html', {'data_list': data_list})

def pending_users(request):
    user = User.objects.filter(status="Verified")
    context = {
        'user': user,
    }
    return render(request, 'admin/pending-users.html', context)

def _preprocess_data(df):
    """Common data preprocessing function for all algorithms"""
    # Feature mappings for categorical variables
    feature_mappings = {
        'protocol_type': {'tcp': 0, 'udp': 1, 'icmp': 2},
        'service': {
            'http': 0, 'ftp': 1, 'ssh': 2, 'dns': 3, 
            'smtp': 4, 'ntp_u': 5, 'eco_i': 6, 'domain_u': 7
        },
        'flag': {'SF': 0, 'S0': 1, 'S1': 2, 'REJ': 3, 'OTH': 4},
        'user_type': {'authenticated': 0, 'unknown': 1, 'suspicious': 2},
        'operation_type': {
            'READ': 0, 'WRITE': 1, 'DELETE': 2, 
            'COPY': 3, 'REPLICATE': 4, 'AUTHENTICATE': 5
        }
    }
    
    # Create a copy to avoid modifying original
    df_processed = df.copy()
    
    # Convert categorical columns using mappings
    for col, mapping in feature_mappings.items():
        if col in df_processed.columns:
            df_processed[col] = df_processed[col].map(mapping).fillna(0)
    
    # Ensure all required columns are present
    required_columns = [
        'src_bytes', 'dst_bytes', 'logged_in', 'count', 'srv_count',
        'diff_srv_rate', 'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
        'dst_host_count', 'resource_usage', 'error_count', 'user_type',
        'operation_type', 'response_time', 'protocol_type', 'service', 'flag'
    ]
    
    # Add missing columns with default values
    for col in required_columns:
        if col not in df_processed.columns:
            df_processed[col] = 0
    
    return df_processed

def _train_and_evaluate(model, X_train, X_test, y_train, y_test, algorithm_name):
    """Common training and evaluation function"""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    
    metrics_data = {
        'algorithm': algorithm_name,
        'accuracy': round(accuracy, 4),
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1_score': round(f1, 4),
    }
    
    return metrics_data, accuracy

def run_algorithm(request, algorithm_func, algorithm_name, template_name):
    """Generic algorithm runner"""
    try:
        dataset = Dataset.objects.first()
        if not dataset:
            messages.error(request, "No dataset available. Please upload a dataset first.")
            return redirect('upload_dataset')
        
        # Read CSV file from the Dataset model
        df = pd.read_csv(dataset.file.path)
        
        # Preprocess the data
        df_processed = _preprocess_data(df)
        
        # Prepare features and target
        X = df_processed.drop(['timestamp', 'Attack Type'], axis=1, errors='ignore')
        y = df_processed['Attack Type']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train and evaluate model
        model = algorithm_func()
        metrics_data, accuracy = _train_and_evaluate(
            model, X_train, X_test, y_train, y_test, algorithm_name
        )
        
        # Store accuracy in session
        request.session[f'{algorithm_name}_accuracy'] = float(accuracy)
        
        # Save the model if it's Random Forest (for user prediction)
        if algorithm_name == 'RandomForest':
            pickle.dump(model, open('rfc.pkl', 'wb'))
            messages.success(request, "Random Forest model saved successfully for user predictions!")
        
        context = {
            'dataset_title': dataset.title,
            'target_column': 'Attack Type',
            'metrics_data': metrics_data,
            'feature_count': X.shape[1],
            'train_samples': X_train.shape[0],
            'test_samples': X_test.shape[0],
            'unique_classes': y.nunique(),
        }
        
        return render(request, template_name, context)
        
    except Exception as e:
        logger.error(f"Error running {algorithm_name}: {str(e)}")
        messages.error(request, f"Error running algorithm: {str(e)}")
        return redirect('view_dataset')

def alg1(request):
    return run_algorithm(
        request, 
        GaussianNB, 
        'GNB', 
        'admin/algorithm-one.html'
    )

def alg2(request):
    return run_algorithm(
        request, 
        lambda: DecisionTreeClassifier(random_state=42), 
        'DecisionTree', 
        'admin/algorithm-two.html'
    )

def alg3(request):
    return run_algorithm(
        request, 
        lambda: RandomForestClassifier(n_estimators=100, random_state=42), 
        'RandomForest', 
        'admin/algorithm-three.html'
    )

def alg4(request):
    return run_algorithm(
        request, 
        lambda: LogisticRegression(random_state=42, max_iter=1000), 
        'LogisticRegression', 
        'admin/algorithm-four.html'
    )

def alg5(request):
    return run_algorithm(
        request, 
        lambda: GradientBoostingClassifier(n_estimators=100, random_state=42), 
        'GradientBoosting', 
        'admin/algorithm-five.html'
    )

def graph_analysis(request):
    algorithm_accuracies = {
        'GNB': request.session.get('GNB_accuracy'),
        'DecisionTree': request.session.get('DecisionTree_accuracy'),
        'RandomForest': request.session.get('RandomForest_accuracy'),
        'LogisticRegression': request.session.get('LogisticRegression_accuracy'),
        'GradientBoosting': request.session.get('GradientBoosting_accuracy'),
    }
    
    # Check if all algorithms have been run
    missing_algorithms = [algo for algo, acc in algorithm_accuracies.items() if acc is None]
    
    if missing_algorithms:
        messages.warning(
            request, 
            f"Please run the following algorithms first: {', '.join(missing_algorithms)}"
        )
        return redirect('alg1')
    
    # Format accuracies as percentages
    formatted_accuracies = {}
    for algo, acc in algorithm_accuracies.items():
        if acc is not None:
            formatted_accuracies[algo] = round(float(acc) * 100, 2)
    
    # Get accuracy values list
    accuracy_values = list(formatted_accuracies.values())
    
    # Calculate statistics
    best_algorithm = max(formatted_accuracies, key=formatted_accuracies.get)
    best_accuracy = max(formatted_accuracies.values())
    min_accuracy = min(formatted_accuracies.values())
    average_accuracy = round(sum(accuracy_values) / len(accuracy_values), 2)
    
    context = {
        'accuracies': formatted_accuracies,
        'algorithms': list(formatted_accuracies.keys()),
        'accuracy_values': accuracy_values,
        'best_algorithm': best_algorithm,
        'best_accuracy': best_accuracy,
        'min_accuracy': min_accuracy,
        'average_accuracy': average_accuracy,
    }
    
    return render(request, 'admin/graph-analysis.html', context)

def accept_user(request, user_id):
    try:
        user = User.objects.get(user_id=user_id)
        user.status = 'Accepted'
        user.save()
        messages.success(request, f"User {user.user_name} has been accepted.")
    except User.DoesNotExist:
        messages.error(request, "User not found.")
    return redirect('pending_users')

def reject_user(request, user_id):
    try:
        user = User.objects.get(user_id=user_id)
        user_name = user.user_name
        user.delete()
        messages.success(request, f"User {user_name} has been rejected and deleted.")
    except User.DoesNotExist:
        messages.error(request, "User not found.")
    return redirect('pending_users')

def delete_user(request, user_id):
    try:
        user = User.objects.get(user_id=user_id)
        user_name = user.user_name
        user.delete()
        messages.success(request, f"User {user_name} has been deleted.")
    except User.DoesNotExist:
        messages.error(request, "User not found.")
    return redirect('all_users')

def generate_sample_dataset(request):
    """Generate and save a sample Hadoop log dataset"""
    if request.method == 'POST':
        try:
            num_records = int(request.POST.get('num_records', 10000))
            df = generate_hadoop_log_dataset(num_records)
            
            # Save to Dataset model
            filename = f"hadoop_security_sample_{num_records}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            
            # Create a temporary file and save the dataset
            import tempfile
            from django.core.files.base import ContentFile
            
            csv_content = df.to_csv(index=False)
            dataset = Dataset(title=filename)
            dataset.file.save(filename, ContentFile(csv_content.encode('utf-8')))
            dataset.save()
            
            messages.success(request, f"Sample dataset with {num_records} records generated successfully!")
            return redirect('view_dataset')
            
        except Exception as e:
            logger.error(f"Sample dataset generation error: {str(e)}")
            messages.error(request, f"Failed to generate sample dataset: {str(e)}")
    
    return render(request, 'admin/generate-sample-dataset.html')

def dataset_statistics(request):
    """Display detailed statistics about the uploaded dataset"""
    datasets = Dataset.objects.all()
    stats_list = []
    
    for dataset in datasets:
        try:
            df = pd.read_csv(dataset.file.path)
            
            stats = {
                'title': dataset.title,
                'total_records': len(df),
                'columns': list(df.columns),
                'attack_type_distribution': df['Attack Type'].value_counts().to_dict(),
                'missing_values': df.isnull().sum().to_dict(),
                'data_types': df.dtypes.to_dict(),
                'numeric_stats': {},
                'categorical_stats': {}
            }
            
            # Numeric statistics
            numeric_columns = df.select_dtypes(include=[np.number]).columns
            for col in numeric_columns:
                stats['numeric_stats'][col] = {
                    'mean': round(df[col].mean(), 2),
                    'std': round(df[col].std(), 2),
                    'min': round(df[col].min(), 2),
                    'max': round(df[col].max(), 2)
                }
            
            # Categorical statistics
            categorical_columns = ['protocol_type', 'service', 'flag', 'user_type', 'operation_type']
            for col in categorical_columns:
                if col in df.columns:
                    stats['categorical_stats'][col] = df[col].value_counts().to_dict()
            
            stats_list.append(stats)
            
        except Exception as e:
            logger.error(f"Error generating statistics for {dataset.title}: {str(e)}")
            stats_list.append({
                'title': dataset.title,
                'error': str(e)
            })
    
    return render(request, 'admin/dataset-statistics.html', {'stats_list': stats_list})