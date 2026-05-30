"""
Data preprocessing script for MDHKT (Strict Student-Level Split Version)
Includes: ASSIST2009, ASSIST2015(Sampled), ASSIST2017, Statics2011(AKT format), Eedi
"""

import os
import pandas as pd
import numpy as np
from collections import defaultdict
import tqdm
import ast
import shutil
import glob

def extract_qc_matrix(input_path: str, output_path: str, num_questions: int = None, num_concepts: int = None):
    """提取 Q-C 矩阵 (修复多知识点下划线分割导致的 Overflow Bug)"""
    print(f"Extracting Q-C matrix from {input_path}")
    qc_pairs = set()
    max_q = 0
    max_c = 0
    
    with open(input_path, 'r', encoding='UTF-8-sig') as f:
        lines = f.readlines()
        for i in tqdm.tqdm(range(0, len(lines), 5), desc='Extracting Q-C pairs'):
            if i + 4 >= len(lines): break
            
            seq_len = int(lines[i + 1].strip())
            # 题目列表
            questions = lines[i + 2].strip().split(',')
            # 知识点列表 (此时还是字符串，不能直接转 int)
            concepts_str_list = lines[i + 3].strip().split(',')
            
            for j in range(seq_len):
                q = int(questions[j])
                max_q = max(max_q, q)
                
                # 关键修复：遇到 "12_34" 这样的多知识点，先按 "_" 拆开，再转 int
                c_str = str(concepts_str_list[j])
                c_list = [int(x) for x in c_str.split('_') if x.strip().isdigit()]
                
                for c in c_list:
                    if c > 0:  # 忽略值为 0 的 padding
                        qc_pairs.add((q, c))
                        max_c = max(max_c, c)
    
    qc_pairs = sorted(list(qc_pairs))
    if num_questions is None: num_questions = max_q
    if num_concepts is None: num_concepts = max_c
    
    qc_matrix = np.zeros((num_questions, num_concepts))
    for q, c in qc_pairs:
        if q <= num_questions and c <= num_concepts:
            qc_matrix[q - 1, c - 1] = 1
            
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame(qc_matrix).to_csv(output_path, header=False, index=False)
    print(f"Q-C matrix saved. Shape: {qc_matrix.shape}")
    return qc_matrix

# ==========================================
# 1. ASSIST2009 (已是 Student Split)
# ==========================================
def preprocess_assist2009(input_path: str, output_dir: str, max_seq_len: int = 1000, split_ratio: float = 0.8):
    print(f"Processing assist2009 dataset (Student-level split)")
    df = pd.read_csv(input_path, encoding='ISO-8859-1', low_memory=False)
    student_sequences = defaultdict(list)
    
    unique_problems = sorted(df['problem_id'].unique())
    problem_to_id = {old_id: new_id + 1 for new_id, old_id in enumerate(unique_problems)}
    
    df['skill_id'] = df['skill_id'].astype(str)
    def extract_all_concepts(skill_str):
        skill_str = str(skill_str).strip()
        if '_' in skill_str:
            return [int(x) for x in skill_str.split('_') if x.strip().isdigit()]
        else:
            try: return [int(skill_str)]
            except ValueError: return [0]
    
    df['skill_id_all'] = df['skill_id'].apply(extract_all_concepts)
    all_concepts = set()
    for concepts in df['skill_id_all']: all_concepts.update(concepts)
    all_concepts.discard(0)
    unique_skills = sorted(all_concepts)
    skill_to_id = {old_id: new_id + 1 for new_id, old_id in enumerate(unique_skills)}
    
    for _, row in tqdm.tqdm(df.iterrows(), total=len(df), desc='Processing assist2009'):
        user_id = int(row['user_id'])
        concepts = row['skill_id_all']
        skill_id = concepts[0] if concepts else 0
        student_sequences[user_id].append({
            'problem_id': problem_to_id[int(row['problem_id'])],
            'skill_id': skill_to_id.get(skill_id, 0),
            'correct': int(row['correct'])
        })
        
    student_ids = list(student_sequences.keys())
    np.random.seed(42)
    np.random.shuffle(student_ids)
    train_student_ids = set(student_ids[:int(len(student_ids) * split_ratio)])
    
    train_data, test_data = [], []
    for user_id, sequence in student_sequences.items():
        if len(sequence) < 2: continue
        if len(sequence) > max_seq_len: sequence = sequence[-max_seq_len:]
        seq_len = len(sequence)
        probs = [str(item['problem_id']) for item in sequence]
        skills = [str(item['skill_id']) for item in sequence]
        ans = [str(item['correct']) for item in sequence]
        
        entry = f"{user_id}\n{seq_len}\n{','.join(probs)}\n{','.join(skills)}\n{','.join(ans)}\n"
        if user_id in train_student_ids: train_data.append(entry)
        else: test_data.append(entry)
        
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'assist2009_pid_train.csv'), 'w', encoding='UTF-8-sig') as f: f.writelines(train_data)
    with open(os.path.join(output_dir, 'assist2009_pid_test.csv'), 'w', encoding='UTF-8-sig') as f: f.writelines(test_data)
    return len(unique_problems), len(unique_skills)

# ==========================================
# 2. ASSIST2015 (修复版: 采样 5000 人并压缩矩阵)
# ==========================================
def preprocess_assist2015_sampled(input_path: str, output_dir: str, max_seq_len: int = 1000, split_ratio: float = 0.8, sample_size: int = 5000):
    print(f"Processing assist2015 dataset (Sampling {sample_size} students to prevent OOM)")
    df = pd.read_csv(input_path)
    
    all_users = df['user_id'].unique()
    np.random.seed(42)
    sampled_users = np.random.choice(all_users, min(sample_size, len(all_users)), replace=False)
    df_sampled = df[df['user_id'].isin(sampled_users)].copy()
    
    # 关键：只在被采样的记录中重新分配连续的 ID，彻底解决内存爆炸
    unique_problems = sorted(df_sampled['log_id'].unique())
    problem_to_id = {old_id: new_id + 1 for new_id, old_id in enumerate(unique_problems)}
    
    unique_skills = sorted(df_sampled['sequence_id'].unique())
    skill_to_id = {old_id: new_id + 1 for new_id, old_id in enumerate(unique_skills)}
    
    student_sequences = defaultdict(list)
    for _, row in tqdm.tqdm(df_sampled.iterrows(), total=len(df_sampled), desc='Processing assist2015'):
        user_id = int(row['user_id'])
        student_sequences[user_id].append({
            'problem_id': problem_to_id[int(row['log_id'])],
            'skill_id': skill_to_id[int(row['sequence_id'])],
            'correct': int(row['correct'])
        })
        
    student_ids = list(student_sequences.keys())
    np.random.shuffle(student_ids)
    train_student_ids = set(student_ids[:int(len(student_ids) * split_ratio)])
    
    train_data, test_data = [], []
    for user_id, sequence in student_sequences.items():
        if len(sequence) < 2: continue
        if len(sequence) > max_seq_len: sequence = sequence[-max_seq_len:]
        seq_len = len(sequence)
        probs = [str(item['problem_id']) for item in sequence]
        skills = [str(item['skill_id']) for item in sequence]
        ans = [str(item['correct']) for item in sequence]
        
        entry = f"{user_id}\n{seq_len}\n{','.join(probs)}\n{','.join(skills)}\n{','.join(ans)}\n"
        if user_id in train_student_ids: train_data.append(entry)
        else: test_data.append(entry)
        
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'assist2015_pid_train.csv'), 'w', encoding='UTF-8-sig') as f: f.writelines(train_data)
    with open(os.path.join(output_dir, 'assist2015_pid_test.csv'), 'w', encoding='UTF-8-sig') as f: f.writelines(test_data)
    print(f"ASSIST2015 Compressed: Questions {len(unique_problems)}, Skills {len(unique_skills)}")
    return len(unique_problems), len(unique_skills)

# ==========================================
# 3. ASSIST2017 (改为严格按学生划分)
# ==========================================
def preprocess_assist2017(input_path: str, output_dir: str, max_seq_len: int = 1200, split_ratio: float = 0.8):
    print(f"Processing assist2017 dataset (Student-level split)")
    df = pd.read_csv(input_path)
    student_sequences = defaultdict(list)
    
    unique_problems = sorted(df['problemId'].unique())
    problem_to_id = {old_id: new_id + 1 for new_id, old_id in enumerate(unique_problems)}
    skill_to_id = {skill: idx + 1 for idx, skill in enumerate(df['skill'].unique())}
    
    for _, row in tqdm.tqdm(df.iterrows(), total=len(df), desc='Processing assist2017'):
        student_sequences[int(row['studentId'])].append({
            'problem_id': problem_to_id[int(row['problemId'])],
            'skill': str(row['skill']) if pd.notna(row['skill']) else '0',
            'correct': int(row['correct'])
        })
        
    student_ids = list(student_sequences.keys())
    np.random.seed(42)
    np.random.shuffle(student_ids)
    train_student_ids = set(student_ids[:int(len(student_ids) * split_ratio)])
    
    train_data, test_data = [], []
    for student_id, sequence in student_sequences.items():
        if len(sequence) < 2: continue
        if len(sequence) > max_seq_len: sequence = sequence[-max_seq_len:]
        seq_len = len(sequence)
        probs = [str(item['problem_id']) for item in sequence]
        skills = [str(skill_to_id.get(item['skill'], 0)) for item in sequence]
        ans = [str(item['correct']) for item in sequence]
        
        entry = f"{student_id}\n{seq_len}\n{','.join(probs)}\n{','.join(skills)}\n{','.join(ans)}\n"
        if student_id in train_student_ids: train_data.append(entry)
        else: test_data.append(entry)
        
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'assist2017_pid_train.csv'), 'w', encoding='UTF-8-sig') as f: f.writelines(train_data)
    with open(os.path.join(output_dir, 'assist2017_pid_test.csv'), 'w', encoding='UTF-8-sig') as f: f.writelines(test_data)
    return len(unique_problems), len(skill_to_id)

# ==========================================
# 4. Statics2011 (单文件解析 + 学生切分)
# ==========================================
def preprocess_statics2011_single(input_csv_path: str, output_dir: str, split_ratio: float = 0.8):
    """处理单个 statics.csv (3行格式)，按学生 8:2 划分，转为 5 行格式"""
    print(f"Processing Statics2011 from single file (Student-level split)")
    
    with open(input_csv_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    sequences = []
    max_q = 0
    
    for i in range(0, len(lines), 3):
        if i + 2 >= len(lines): break
        ids_str = lines[i+1].strip()
        answers_str = lines[i+2].strip()
        if not ids_str or not answers_str: continue
        
        ids = ids_str.split(',')
        answers = answers_str.split(',')
        if len(ids) < 2: continue
        
        ids_int = [int(x) for x in ids]
        max_q = max(max_q, max(ids_int))
        sequences.append({'ids': ids, 'answers': answers, 'seq_len': len(ids)})
        
    # 随机打乱序列（因为每条序列代表一个学生）
    np.random.seed(42)
    np.random.shuffle(sequences)
    
    num_train = int(len(sequences) * split_ratio)
    train_data, test_data = [], []
    
    for idx, seq in enumerate(sequences):
        student_id = idx + 1
        entry = f"{student_id}\n{seq['seq_len']}\n{','.join(seq['ids'])}\n{','.join(seq['ids'])}\n{','.join(seq['answers'])}\n"
        if idx < num_train: train_data.append(entry)
        else: test_data.append(entry)
        
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'statics2011_pid_train.csv'), 'w', encoding='UTF-8-sig') as f: f.writelines(train_data)
    with open(os.path.join(output_dir, 'statics2011_pid_test.csv'), 'w', encoding='UTF-8-sig') as f: f.writelines(test_data)
    print(f"Statics2011: Train sequences {len(train_data)}, Test sequences {len(test_data)}, Concepts {max_q}")
    return max_q, max_q  # Statics 中题目和概念通常使用同一个ID体系

# ==========================================
# 5. Eedi (保持你的原样)
# ==========================================
def preprocess_eedi_task_1_2(train_csv_path: str, q_meta_path: str, output_dir: str, max_seq_len: int = 1000, split_ratio: float = 0.8, sample_size: int = 5000):
    print(f"Processing Eedi Task 1&2 dataset (Sampling {sample_size} students)...")
    q_meta_df = pd.read_csv(q_meta_path)
    q_to_concepts = {}
    unique_concepts = set()
    
    for _, row in q_meta_df.iterrows():
        q_id = int(row['QuestionId'])
        try:
            concepts = ast.literal_eval(str(row['SubjectId']))
            if not isinstance(concepts, list): concepts = [concepts]
        except: concepts = [0]
        valid_concepts = [int(c) for c in concepts]
        q_to_concepts[q_id] = valid_concepts
        unique_concepts.update(valid_concepts)
    unique_concepts.discard(0)
    
    df = pd.read_csv(train_csv_path)
    all_users = df['UserId'].unique()
    np.random.seed(42)
    sampled_users = np.random.choice(all_users, min(sample_size, len(all_users)), replace=False)
    df_sampled = df[df['UserId'].isin(sampled_users)].copy()
    
    student_sequences = defaultdict(list)
    unique_problems = set()
    
    for _, row in tqdm.tqdm(df_sampled.iterrows(), total=len(df_sampled), desc='Building Eedi sequences'):
        u_id, q_id, correct = int(row['UserId']), int(row['QuestionId']), int(row['IsCorrect'])
        tags_str = "_".join(map(str, q_to_concepts.get(q_id, [0])))
        unique_problems.add(q_id)
        student_sequences[u_id].append({'problem_id': q_id, 'tags_str': tags_str, 'correct': correct})
        
    problem_to_id = {old_id: new_id + 1 for new_id, old_id in enumerate(sorted(list(unique_problems)))}
    concept_to_id = {old_id: new_id + 1 for new_id, old_id in enumerate(sorted(list(unique_concepts)))}
    
    def remap_tags(tags_str):
        mapped = [str(concept_to_id[int(tag)]) for tag in tags_str.split('_') if tag.isdigit() and int(tag) in concept_to_id]
        return "_".join(mapped) if mapped else "0"

    student_ids = list(student_sequences.keys())
    np.random.shuffle(student_ids)
    train_student_ids = set(student_ids[:int(len(student_ids) * split_ratio)])
    
    train_data, test_data = [], []
    for user_id, sequence in student_sequences.items():
        if len(sequence) < 2: continue
        if len(sequence) > max_seq_len: sequence = sequence[-max_seq_len:]
        seq_len = len(sequence)
        probs = [str(problem_to_id[item['problem_id']]) for item in sequence]
        skills = [remap_tags(item['tags_str']) for item in sequence]
        ans = [str(item['correct']) for item in sequence]
        entry = f"{user_id}\n{seq_len}\n{','.join(probs)}\n{','.join(skills)}\n{','.join(ans)}\n"
        if user_id in train_student_ids: train_data.append(entry)
        else: test_data.append(entry)
        
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'eedi_pid_train.csv'), 'w', encoding='UTF-8-sig') as f: f.writelines(train_data)
    with open(os.path.join(output_dir, 'eedi_pid_test.csv'), 'w', encoding='UTF-8-sig') as f: f.writelines(test_data)
    return len(unique_problems), len(unique_concepts)


def preprocess_ednet(kt1_dir: str, questions_csv_path: str, output_dir: str, max_seq_len: int = 1000, split_ratio: float = 0.8, sample_size: int = 5000):
    """
    预处理 EdNet KT1 数据集，随机采样 5000 名学生，并严格按学生 8:2 划分
    """
    print(f"\nProcessing EdNet KT1 dataset (Sampling {sample_size} students to prevent OOM)...")
    
    # 1. 读取题目元数据
    print(f"Loading questions metadata from {questions_csv_path}...")
    questions_df = pd.read_csv(questions_csv_path)
    q_meta = {}
    for _, row in questions_df.iterrows():
        q_id = str(row['question_id'])
        tags = str(row['tags']).strip()
        # EdNet 中有些题目没有 tags，用 0 填充
        if tags == 'nan' or tags == '-1':
            tags = '0'
        else:
            # EdNet 原始 tag 是分号分隔的 (如 "131;149")，转为下划线以便兼容 MDHKT
            tags = tags.replace(';', '_') 
        q_meta[q_id] = {'correct_answer': str(row['correct_answer']).strip(), 'tags': tags}

    # 2. 获取学生文件并随机采样 5000 人
    all_files = glob.glob(os.path.join(kt1_dir, "u*.csv"))
    print(f"Found {len(all_files)} total students. Sampling {sample_size}...")
    np.random.seed(42) # 固定随机种子，确保每次采样的 5000 人一样
    sampled_files = np.random.choice(all_files, min(sample_size, len(all_files)), replace=False)
    
    student_sequences = defaultdict(list)
    unique_problems = set()
    unique_concepts = set()
    
    # 3. 提取学生的交互记录
    for file_path in tqdm.tqdm(sampled_files, desc='Processing sampled students'):
        user_id = int(os.path.basename(file_path).split('.')[0][1:])
        df = pd.read_csv(file_path)
        df = df.sort_values('timestamp') # 确保按时间戳排序
        
        for _, row in df.iterrows():
            q_id = str(row['question_id'])
            # 过滤掉没有元数据的题目
            if q_id not in q_meta: 
                continue
            
            user_answer = str(row['user_answer']).strip()
            # 比对答案，生成 0/1 正误标签
            correct = 1 if user_answer == q_meta[q_id]['correct_answer'] else 0
            tags_str = q_meta[q_id]['tags']
            
            unique_problems.add(q_id)
            for tag in tags_str.split('_'):
                if tag.isdigit(): 
                    unique_concepts.add(int(tag))
                    
            student_sequences[user_id].append({
                'problem_id': q_id, 
                'tags_str': tags_str, 
                'correct': correct
            })

    # 4. 重新映射 ID (转换为 1-N 连续索引，避免矩阵稀疏导致 OOM)
    sorted_problems = sorted(list(unique_problems))
    problem_to_id = {old_id: new_id + 1 for new_id, old_id in enumerate(sorted_problems)}
    
    sorted_concepts = sorted(list(unique_concepts))
    concept_to_id = {old_id: new_id + 1 for new_id, old_id in enumerate(sorted_concepts)}
    
    def remap_tags(tags_str):
        mapped = [str(concept_to_id[int(tag)]) for tag in tags_str.split('_') if tag.isdigit() and int(tag) in concept_to_id]
        return "_".join(mapped) if mapped else "0"

    # 5. 严格按学生划分训练/测试集
    student_ids = list(student_sequences.keys())
    np.random.shuffle(student_ids)
    train_student_ids = set(student_ids[:int(len(student_ids) * split_ratio)])
    
    train_data, test_data = [], []
    for user_id, sequence in student_sequences.items():
        if len(sequence) < 2: continue
        if len(sequence) > max_seq_len: sequence = sequence[-max_seq_len:]
        
        seq_len = len(sequence)
        probs = [str(problem_to_id[item['problem_id']]) for item in sequence]
        skills = [remap_tags(item['tags_str']) for item in sequence]
        ans = [str(item['correct']) for item in sequence]
        
        # 组装为 MDHKT 的 5 行格式
        entry = f"{user_id}\n{seq_len}\n{','.join(probs)}\n{','.join(skills)}\n{','.join(ans)}\n"
        
        if user_id in train_student_ids: 
            train_data.append(entry)
        else: 
            test_data.append(entry)
            
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'ednet_pid_train.csv'), 'w', encoding='UTF-8-sig') as f: f.writelines(train_data)
    with open(os.path.join(output_dir, 'ednet_pid_test.csv'), 'w', encoding='UTF-8-sig') as f: f.writelines(test_data)
        
    print(f"EdNet Data Processed: {len(train_data)} train seqs, {len(test_data)} test seqs.")
    print(f"EdNet Unique Questions: {len(unique_problems)}, Unique Concepts: {len(unique_concepts)}")
    
    return len(unique_problems), len(unique_concepts)


# ==========================================
# 6. ASSIST2012 (严格对齐 MDHKT 格式)
# ==========================================
def preprocess_assist2012(input_path: str, output_dir: str, max_seq_len: int = 1000, split_ratio: float = 0.8, min_inter_num: int = 10):
    print(f"Processing assist2012 dataset (Student-level split, K-core filtering)")
    df = pd.read_csv(input_path, low_memory=False)
    
    # 1. 清洗：剔除没有知识点和题目的脏数据
    df = df.dropna(subset=['user_id', 'problem_id', 'skill_id', 'correct'])
    df['correct'] = df['correct'].astype(int)
    df = df[df['correct'].isin([0, 1])]
    
    # 2. 过滤低频数据，防止图矩阵 OOM
    prob_counts = df['problem_id'].value_counts()
    valid_probs = prob_counts[prob_counts >= min_inter_num].index
    df = df[df['problem_id'].isin(valid_probs)]
    
    user_counts = df['user_id'].value_counts()
    valid_users = user_counts[user_counts >= min_inter_num].index
    df = df[df['user_id'].isin(valid_users)]
    
    # 3. 确保时序顺序 (修复毫秒 Bug)
    if 'start_time' in df.columns:
        # 将时间转换为字符串，按小数点切分并只保留秒级前面的部分，忽略解析错误
        df['start_time'] = pd.to_datetime(df['start_time'].astype(str).str.split('.').str[0], errors='coerce')
        # 按照 user_id 和 纯净的 start_time 进行排序
        df = df.sort_values(by=['user_id', 'start_time'])
        
    student_sequences = defaultdict(list)
    
    # 4. 题目连续编码 (关键：必须从 1 开始)
    unique_problems = sorted(df['problem_id'].unique())
    problem_to_id = {old_id: new_id + 1 for new_id, old_id in enumerate(unique_problems)}
    
    # 5. 知识点处理
    df['skill_id'] = df['skill_id'].astype(str)
    def extract_all_concepts(skill_str):
        skill_str = str(skill_str).strip()
        import re
        parts = re.split(r'[_;,]', skill_str)
        res = []
        for x in parts:
            x = x.strip()
            if x.replace('.','',1).isdigit():
                res.append(int(float(x)))
        return res if res else [0]
        
    df['skill_id_all'] = df['skill_id'].apply(extract_all_concepts)
    all_concepts = set()
    for concepts in df['skill_id_all']: all_concepts.update(concepts)
    all_concepts.discard(0)
    unique_skills = sorted(all_concepts)
    skill_to_id = {old_id: new_id + 1 for new_id, old_id in enumerate(unique_skills)}
    
    for _, row in tqdm.tqdm(df.iterrows(), total=len(df), desc='Processing assist2012'):
        user_id = int(row['user_id'])
        concepts = row['skill_id_all']
        # 遵循 ASSIST2009 的逻辑，取主知识点
        skill_id = concepts[0] if concepts else 0
        
        student_sequences[user_id].append({
            'problem_id': problem_to_id[int(float(row['problem_id']))],
            'skill_id': skill_to_id.get(skill_id, 0),
            'correct': int(float(row['correct']))
        })
        
    # 6. 按学生 8:2 随机划分
    student_ids = list(student_sequences.keys())
    np.random.seed(42)
    np.random.shuffle(student_ids)
    train_student_ids = set(student_ids[:int(len(student_ids) * split_ratio)])
    
    train_data, test_data = [], []
    for user_id, sequence in student_sequences.items():
        if len(sequence) < 2: continue
        if len(sequence) > max_seq_len: sequence = sequence[-max_seq_len:]
        seq_len = len(sequence)
        probs = [str(item['problem_id']) for item in sequence]
        skills = [str(item['skill_id']) for item in sequence]
        ans = [str(item['correct']) for item in sequence]
        
        # 严格的 MDHKT 5行格式
        entry = f"{user_id}\n{seq_len}\n{','.join(probs)}\n{','.join(skills)}\n{','.join(ans)}\n"
        
        if user_id in train_student_ids: train_data.append(entry)
        else: test_data.append(entry)
        
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'assist2012_pid_train.csv'), 'w', encoding='UTF-8-sig') as f: f.writelines(train_data)
    with open(os.path.join(output_dir, 'assist2012_pid_test.csv'), 'w', encoding='UTF-8-sig') as f: f.writelines(test_data)
    
    print(f"ASSIST2012 Processed: Questions {len(unique_problems)}, Skills {len(unique_skills)}")
    return len(unique_problems), len(unique_skills)




if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, '../data')
    hypergraph_dir = os.path.join(dataset_dir, 'H')
    
    print("=" * 50)
    print("Data Preprocessing for MDHKT (Strict Student Split)")
    print("=" * 50)
    
    print("\n1. Processing assist2009 dataset...")
    assist2009_input = os.path.join(dataset_dir, 'assist2009/skill_builder_data_corrected_collapsed.csv')
    assist2009_output = os.path.join(dataset_dir, 'assist2009')
    num_q_2009, num_s_2009 = preprocess_assist2009(assist2009_input, assist2009_output)
    
    print("\n2. Processing assist2015 dataset (Sampled to prevent OOM)...")
    assist2015_input = os.path.join(dataset_dir, 'assist2015/2015_100_skill_builders_main_problems.csv')
    assist2015_output = os.path.join(dataset_dir, 'assist2015')
    num_q_2015, num_s_2015 = preprocess_assist2015_sampled(assist2015_input, assist2015_output)
    
    print("\n3. Processing assist2017 dataset (Fixed Student Split)...")
    assist2017_input = os.path.join(dataset_dir, 'assist2017/Dataset.csv')
    assist2017_output = os.path.join(dataset_dir, 'assist2017')
    num_q_2017, num_s_2017 = preprocess_assist2017(assist2017_input, assist2017_output)
    
    print("\n4. Processing Statics2011 dataset (Single file parsing)...")
    # 假设你的文件名为 statics.csv 且放在 data/statics 目录下
    statics_input = os.path.join(dataset_dir, 'statics/statics.csv')
    statics_output = os.path.join(dataset_dir, 'statics2011')
    num_q_stat, num_s_stat = preprocess_statics2011_single(statics_input, statics_output)
    
    print("\n5. Processing Eedi dataset...")
    eedi_train_csv = os.path.join(dataset_dir, 'eedi/train_data/train_task_1_2.csv')
    eedi_meta_csv = os.path.join(dataset_dir, 'eedi/metadata/question_metadata_task_1_2.csv')
    eedi_output = os.path.join(dataset_dir, 'eedi')
    num_q_eedi, num_s_eedi = preprocess_eedi_task_1_2(eedi_train_csv, eedi_meta_csv, eedi_output)
    
    print("\n6. Extracting Q-C matrices for all datasets...")
    extract_qc_matrix(os.path.join(assist2009_output, 'assist2009_pid_train.csv'), os.path.join(hypergraph_dir, 'assist2009.csv'), num_q_2009, num_s_2009)
    extract_qc_matrix(os.path.join(assist2015_output, 'assist2015_pid_train.csv'), os.path.join(hypergraph_dir, 'assist2015.csv'), num_q_2015, num_s_2015)
    extract_qc_matrix(os.path.join(assist2017_output, 'assist2017_pid_train.csv'), os.path.join(hypergraph_dir, 'assist2017.csv'), num_q_2017, num_s_2017)
    extract_qc_matrix(os.path.join(statics_output, 'statics2011_pid_train.csv'), os.path.join(hypergraph_dir, 'statics2011.csv'), num_q_stat, num_s_stat)
    extract_qc_matrix(os.path.join(eedi_output, 'eedi_pid_train.csv'), os.path.join(hypergraph_dir, 'eedi.csv'), num_q_eedi, num_s_eedi)


    print("\n7. Processing EdNet dataset...")
    # 指向你刚刚移入 data 目录的文件夹
    kt1_dir = os.path.join(dataset_dir, 'KT1') 
    questions_csv = os.path.join(dataset_dir, 'EdNet-Contents/contents/questions.csv')
    ednet_output = os.path.join(dataset_dir, 'ednet')
    
    num_q_ednet, num_s_ednet = preprocess_ednet(kt1_dir, questions_csv, ednet_output)
    
    print("\n  7.1 Extracting Q-C matrix for EdNet...")
    extract_qc_matrix(
        os.path.join(ednet_output, 'ednet_pid_train.csv'), 
        os.path.join(hypergraph_dir, 'ednet.csv'), 
        num_q_ednet, 
        num_s_ednet
    )

    print("\n8. Processing assist2012 dataset...")
    # 假设你的原始数据放在 data/assist2012 目录下
    assist2012_input = os.path.join(dataset_dir, 'assist2012/2012-2013-data-with-predictions-4-final.csv')
    assist2012_output = os.path.join(dataset_dir, 'assist2012')
    num_q_2012, num_s_2012 = preprocess_assist2012(assist2012_input, assist2012_output)
    
    # 在提取 QC 矩阵的步骤中加入 2012：
    print("\n  Extracting Q-C matrix for assist2012...")
    extract_qc_matrix(
        os.path.join(assist2012_output, 'assist2012_pid_train.csv'), 
        os.path.join(hypergraph_dir, 'assist2012.csv'), 
        num_q_2012, 
        num_s_2012
    )


    print("\n" + "=" * 50)
    print("ALL DATASETS ARE READY FOR DGEKT/MDHKT!")
    print("=" * 50)