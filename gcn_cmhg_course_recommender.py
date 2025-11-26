# gcn_cmhg_course_recommender_fixed.py
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import networkx as nx
import torch
from torch import nn

# ---------------------------
# CONFIG
# ---------------------------
K = 3
EMB_DIM = 64
LR = 0.001
BATCH_SIZE = 1024
EPOCHS = 20
L2_REG = 1e-4
TOP_K = 10

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------------------------
# LOAD CSVs (adjust file paths)
# ---------------------------
students_df = pd.read_csv("students.csv")                  # student_id, major, year, GPA, clubs
professors_df = pd.read_csv("professors.csv")              # prof_id, department, teaching_experience, rating
courses_df = pd.read_csv("courses.csv")                    # course_id, course_name, department, course_level, credits, difficulty

student_friend = pd.read_csv("student_friend_edges.csv")   # student_id_1, student_id_2
student_course = pd.read_csv("student_course_edges.csv")   # student_id, course_id   (positive interactions)
prof_course = pd.read_csv("prof_course_edges.csv")         # prof_id, course_id
student_prof = pd.read_csv("student_prof_edges.csv")       # student_id, prof_id

# ---------------------------
# ID mappings
# ---------------------------
student_ids = students_df['student_id'].unique().tolist()
course_ids = courses_df['course_id'].unique().tolist()
prof_ids = professors_df['prof_id'].unique().tolist()

student2idx = {sid: i for i, sid in enumerate(student_ids)}
course2idx = {cid: i for i, cid in enumerate(course_ids)}
prof2idx = {pid: i for i, pid in enumerate(prof_ids)}

n_students = len(student2idx)
n_courses = len(course2idx)
n_profs = len(prof2idx)

print(f"n_students={n_students}, n_courses={n_courses}, n_profs={n_profs}")

# safe helper
def to_idx(val, mapping):
    return mapping.get(val, None)

# ---------------------------
# Build base edge lists
# ---------------------------
# student -> course (positive interactions)
sc_src, sc_dst = [], []
for _, row in student_course.iterrows():
    s = to_idx(row['student_id'], student2idx)
    c = to_idx(row['course_id'], course2idx)
    if s is None or c is None:
        continue
    sc_src.append(s)
    sc_dst.append(c)

# course -> student (reverse)
cs_src = sc_dst.copy()
cs_dst = sc_src.copy()

# student-student (friends) undirected (both directions)
ss_src, ss_dst = [], []
for _, row in student_friend.iterrows():
    a = to_idx(row['student_id_1'], student2idx)
    b = to_idx(row['student_id_2'], student2idx)
    if a is None or b is None:
        continue
    ss_src += [a, b]
    ss_dst += [b, a]

# prof -> course and reverse course -> prof
pc_src, pc_dst = [], []
for _, row in prof_course.iterrows():
    p = to_idx(row['prof_id'], prof2idx)
    c = to_idx(row['course_id'], course2idx)
    if p is None or c is None:
        continue
    pc_src.append(p)
    pc_dst.append(c)
# reverse:
cp_src = pc_dst.copy()
cp_dst = pc_src.copy()

# student -> prof (student has relationship with prof), and reverse
sp_src, sp_dst = [], []
for _, row in student_prof.iterrows():
    s = to_idx(row['student_id'], student2idx)
    p = to_idx(row['prof_id'], prof2idx)
    if s is None or p is None:
        continue
    sp_src.append(s)
    sp_dst.append(p)
# reverse:
ps_src = sp_dst.copy()
ps_dst = sp_src.copy()

# ---------------------------
# Create relations as tuples: (src_type, dst_type, src_idx_tensor, dst_idx_tensor)
# valid types: 'student', 'course', 'prof'
# ---------------------------
relations = []

# course -> student (cs)
if len(cs_src) > 0:
    relations.append(('course', 'student', torch.tensor(cs_src, dtype=torch.long), torch.tensor(cs_dst, dtype=torch.long)))
# student -> course (sc)
if len(sc_src) > 0:
    relations.append(('student', 'course', torch.tensor(sc_src, dtype=torch.long), torch.tensor(sc_dst, dtype=torch.long)))
# student -> student (ss)
if len(ss_src) > 0:
    relations.append(('student', 'student', torch.tensor(ss_src, dtype=torch.long), torch.tensor(ss_dst, dtype=torch.long)))
# prof -> course (pc)
if len(pc_src) > 0:
    relations.append(('prof', 'course', torch.tensor(pc_src, dtype=torch.long), torch.tensor(pc_dst, dtype=torch.long)))
# course -> prof (cp)
if len(cp_src) > 0:
    relations.append(('course', 'prof', torch.tensor(cp_src, dtype=torch.long), torch.tensor(cp_dst, dtype=torch.long)))
# student -> prof (sp)
if len(sp_src) > 0:
    relations.append(('student', 'prof', torch.tensor(sp_src, dtype=torch.long), torch.tensor(sp_dst, dtype=torch.long)))
# prof -> student (ps)
if len(ps_src) > 0:
    relations.append(('prof', 'student', torch.tensor(ps_src, dtype=torch.long), torch.tensor(ps_dst, dtype=torch.long)))

# ---------------------------
# COMMUNITY DETECTION (LPA) on student-course bipartite graph
# ---------------------------
G = nx.Graph()
for i in range(n_students):
    G.add_node(f"s_{i}", bipartite='student')
for j in range(n_courses):
    G.add_node(f"c_{j}", bipartite='course')

for s_idx, c_idx in zip(sc_src, sc_dst):
    G.add_edge(f"s_{s_idx}", f"c_{c_idx}")

# run Label Propagation Algorithm (asynchronous)
communities = list(nx.algorithms.community.asyn_lpa_communities(G, weight=None))
print(f"Found {len(communities)} communities")

central_students_idx = []
central_courses_idx = []
for comm in communities:
    # pick node with highest degree
    central = max(comm, key=lambda n: G.degree[n])
    if central.startswith("s_"):
        central_students_idx.append(int(central.split("_")[1]))
    else:
        central_courses_idx.append(int(central.split("_")[1]))

print("central_students_idx (sample):", central_students_idx[:5])
print("central_courses_idx (sample):", central_courses_idx[:5])

# ---------------------------
# Build HPAA relations including connections to professors (option B)
# For each central student/course, create edges to ALL nodes of each type:
# - central_student -> all students
# - central_student -> all courses
# - central_student -> all profs   <-- new (per your option B)
# - central_course  -> all students
# - central_course  -> all courses
# - central_course  -> all profs   <-- new
# Note: connecting central nodes to profs allows distant prof info to reach nodes
# ---------------------------
hpaa_relations = []

# helper to expand connections
def expand_connections(src_indices, src_type, dst_type_count, dst_type_name):
    """
    src_indices: list of source integer indices
    returns (src_idx_tensor, dst_idx_tensor) for src_type -> dst_type_name
    """
    if len(src_indices) == 0:
        return None, None
    src_idx = torch.tensor(src_indices, dtype=torch.long).repeat_interleave(dst_type_count)
    dst_idx = torch.tensor(list(range(dst_type_count)), dtype=torch.long).repeat(len(src_indices))
    return src_idx, dst_idx

# central students -> students, courses, profs
if len(central_students_idx) > 0:
    s_s_src, s_s_dst = expand_connections(central_students_idx, 'student', n_students, 'student')
    s_c_src, s_c_dst = expand_connections(central_students_idx, 'student', n_courses, 'course')
    s_p_src, s_p_dst = expand_connections(central_students_idx, 'student', n_profs, 'prof')
    if s_s_src is not None:
        hpaa_relations.append(('student', 'student', s_s_src, s_s_dst))
    if s_c_src is not None:
        hpaa_relations.append(('student', 'course', s_c_src, s_c_dst))
    if s_p_src is not None:
        hpaa_relations.append(('student', 'prof', s_p_src, s_p_dst))

# central courses -> students, courses, profs
if len(central_courses_idx) > 0:
    c_s_src, c_s_dst = expand_connections(central_courses_idx, 'course', n_students, 'student')
    c_c_src, c_c_dst = expand_connections(central_courses_idx, 'course', n_courses, 'course')
    c_p_src, c_p_dst = expand_connections(central_courses_idx, 'course', n_profs, 'prof')
    if c_s_src is not None:
        hpaa_relations.append(('course', 'student', c_s_src, c_s_dst))
    if c_c_src is not None:
        hpaa_relations.append(('course', 'course', c_c_src, c_c_dst))
    if c_p_src is not None:
        hpaa_relations.append(('course', 'prof', c_p_src, c_p_dst))

# ---------------------------
# Validation: ensure no out-of-bounds indices
# ---------------------------
def validate_relations(rel_list, n_students, n_courses, n_profs):
    for (src_t, dst_t, s_idx, d_idx) in rel_list:
        if d_idx.numel() == 0:
            continue
        max_dst = int(d_idx.max().item())
        if dst_t == 'student':
            assert max_dst < n_students, f"Invalid dst index {max_dst} for student (n_students={n_students}) in relation {src_t}->{dst_t}"
        elif dst_t == 'course':
            assert max_dst < n_courses, f"Invalid dst index {max_dst} for course (n_courses={n_courses}) in relation {src_t}->{dst_t}"
        elif dst_t == 'prof':
            assert max_dst < n_profs, f"Invalid dst index {max_dst} for prof (n_profs={n_profs}) in relation {src_t}->{dst_t}"
        else:
            raise ValueError(f"Unknown dst_type: {dst_t}")

# Validate both sets
validate_relations(relations, n_students, n_courses, n_profs)
validate_relations(hpaa_relations, n_students, n_courses, n_profs)
print("Relation validation passed — all dst indices within bounds.")

# ---------------------------
# Move relations to device for speed
# ---------------------------
relations_dev = []
for (src, dst, s_idx, d_idx) in relations:
    relations_dev.append((src, dst, s_idx.to(device), d_idx.to(device)))

hpaa_dev = []
for (src, dst, s_idx, d_idx) in hpaa_relations:
    hpaa_dev.append((src, dst, s_idx.to(device), d_idx.to(device)))

# ---------------------------
# Model: LightGCN-like + HPAA
# ---------------------------
class GCNCMHG(nn.Module):
    def __init__(self, n_students, n_courses, n_profs, emb_dim=64, K=3):
        super().__init__()
        self.n_students = n_students
        self.n_courses = n_courses
        self.n_profs = n_profs
        self.emb_dim = emb_dim
        self.K = K

        self.student_emb = nn.Embedding(n_students, emb_dim)
        self.course_emb = nn.Embedding(n_courses, emb_dim)
        self.prof_emb = nn.Embedding(n_profs, emb_dim)

        nn.init.xavier_uniform_(self.student_emb.weight)
        nn.init.xavier_uniform_(self.course_emb.weight)
        nn.init.xavier_uniform_(self.prof_emb.weight)

    def propagate_once(self, emb_dict, relations_for_update, add_self=False):
        new_student = torch.zeros_like(emb_dict['student'])
        new_course = torch.zeros_like(emb_dict['course'])
        new_prof = torch.zeros_like(emb_dict['prof'])

        deg_student = torch.zeros(self.n_students, device=emb_dict['student'].device)
        deg_course = torch.zeros(self.n_courses, device=emb_dict['course'].device)
        deg_prof = torch.zeros(self.n_profs, device=emb_dict['prof'].device)

        for src_type, dst_type, src_idx, dst_idx in relations_for_update:
            # map src_type to the correct embedding tensor
            if src_type == 'student':
                src_embs = emb_dict['student'][src_idx]
            elif src_type == 'course':
                src_embs = emb_dict['course'][src_idx]
            elif src_type == 'prof':
                src_embs = emb_dict['prof'][src_idx]
            else:
                raise ValueError(f"Unknown src_type {src_type}")

            # accumulate
            if dst_type == 'student':
                new_student.index_add_(0, dst_idx, src_embs)
                deg_student.index_add_(0, dst_idx, torch.ones_like(dst_idx, dtype=torch.float))
            elif dst_type == 'course':
                new_course.index_add_(0, dst_idx, src_embs)
                deg_course.index_add_(0, dst_idx, torch.ones_like(dst_idx, dtype=torch.float))
            elif dst_type == 'prof':
                new_prof.index_add_(0, dst_idx, src_embs)
                deg_prof.index_add_(0, dst_idx, torch.ones_like(dst_idx, dtype=torch.float))
            else:
                raise ValueError(f"Unknown dst_type {dst_type}")

        deg_student = deg_student.clamp(min=1.0)
        deg_course = deg_course.clamp(min=1.0)
        deg_prof = deg_prof.clamp(min=1.0)

        new_student = new_student / deg_student.unsqueeze(1)
        new_course = new_course / deg_course.unsqueeze(1)
        new_prof = new_prof / deg_prof.unsqueeze(1)

        if add_self:
            new_student = new_student + emb_dict['student']
            new_course = new_course + emb_dict['course']
            new_prof = new_prof + emb_dict['prof']

        return {'student': new_student, 'course': new_course, 'prof': new_prof}

    def forward(self, relations, hpaa_relations):
        # initial embeddings (layer 0)
        emb_s = self.student_emb.weight
        emb_c = self.course_emb.weight
        emb_p = self.prof_emb.weight

        all_s = [emb_s]
        all_c = [emb_c]
        all_p = [emb_p]

        emb_dict = {'student': emb_s, 'course': emb_c, 'prof': emb_p}

        # K layers (first K-1 without self, last with self)
        for k in range(self.K):
            add_self = (k == self.K - 1)
            emb_dict = self.propagate_once(emb_dict, relations, add_self=add_self)
            all_s.append(emb_dict['student'])
            all_c.append(emb_dict['course'])
            all_p.append(emb_dict['prof'])

        # HPAA on top of K-layer outputs; we use the final layer outputs as HPAA inputs
        hpaa_input = {'student': all_s[-1].detach(), 'course': all_c[-1].detach(), 'prof': all_p[-1].detach()}
        hpaa_out = self.propagate_once(hpaa_input, hpaa_relations, add_self=True)

        # Combine: average initial + K layer outputs + HPAA
        s_stack = torch.stack(all_s + [hpaa_out['student']], dim=0)
        c_stack = torch.stack(all_c + [hpaa_out['course']], dim=0)
        p_stack = torch.stack(all_p + [hpaa_out['prof']], dim=0)

        s_final = torch.mean(s_stack, dim=0)
        c_final = torch.mean(c_stack, dim=0)
        p_final = torch.mean(p_stack, dim=0)

        return s_final, c_final, p_final

# ---------------------------
# Build user_pos dict for sampling
# ---------------------------
user_pos = defaultdict(set)
for s, c in zip(sc_src, sc_dst):
    user_pos[int(s)].add(int(c))

if len(user_pos) == 0:
    raise RuntimeError("No user-item interactions found. Check student_course_edges.csv")

# ---------------------------
# BPR sampler
# ---------------------------
def sample_bpr_batch(batch_size):
    users = random.choices(list(user_pos.keys()), k=batch_size)
    pos_items = []
    neg_items = []
    for u in users:
        pos = random.choice(list(user_pos[u]))
        neg = random.randrange(n_courses)
        while neg in user_pos[u]:
            neg = random.randrange(n_courses)
        pos_items.append(pos)
        neg_items.append(neg)
    return torch.tensor(users, dtype=torch.long), torch.tensor(pos_items, dtype=torch.long), torch.tensor(neg_items, dtype=torch.long)

# ---------------------------
# Instantiate model and optimizer
# ---------------------------
model = GCNCMHG(n_students, n_courses, n_profs, emb_dim=EMB_DIM, K=K).to(device)
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.0)

# ---------------------------
# Training loop
# ---------------------------
print("Start training...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    # heuristic: number of batches per epoch (you can change)
    iters = max(1, (len(user_pos) * 10) // max(1, BATCH_SIZE))
    for _ in range(iters):
        u, i_pos, j_neg = sample_bpr_batch(BATCH_SIZE)
        u = u.to(device); i_pos = i_pos.to(device); j_neg = j_neg.to(device)

        s_final, c_final, p_final = model(relations_dev, hpaa_dev)

        u_emb = s_final[u]               # [B, d]
        pos_emb = c_final[i_pos]         # [B, d]
        neg_emb = c_final[j_neg]         # [B, d]

        x_pos = torch.sum(u_emb * pos_emb, dim=1)
        x_neg = torch.sum(u_emb * neg_emb, dim=1)

        loss = -torch.mean(torch.log(torch.sigmoid(x_pos - x_neg) + 1e-8))
        l2 = (u_emb.norm(2).pow(2) + pos_emb.norm(2).pow(2) + neg_emb.norm(2).pow(2)) / (BATCH_SIZE)
        loss = loss + L2_REG * l2

        opt.zero_grad()
        loss.backward()
        opt.step()

        total_loss += loss.item()

    avg_loss = total_loss / iters
    print(f"Epoch {epoch}/{EPOCHS} avg_loss={avg_loss:.6f}")

# ---------------------------
# Recommendation function
# ---------------------------
model.eval()
with torch.no_grad():
    s_final, c_final, p_final = model(relations_dev, hpaa_dev)

def recommend_for_student(student_idx, topk=TOP_K, exclude_known=True):
    student_vec = s_final[student_idx].cpu().numpy()
    scores = c_final.cpu().numpy().dot(student_vec)
    if exclude_known:
        for pos in user_pos.get(student_idx, []):
            scores[pos] = -1e9
    topk_idx = np.argsort(-scores)[:topk]
    return topk_idx, scores[topk_idx]

# example
example_student = 0
topk_idxs, topk_scores = recommend_for_student(example_student, topk=10)
print(f"Top-{len(topk_idxs)} recommendations for student {example_student}: {topk_idxs}")

# ------------------------------------------
# Get Student Details + Recommended Course Names
# ------------------------------------------

def show_student_and_recommendations(student_idx, topk=10):
    """
    Prints:
    - Student details (from students.csv)
    - Top-K recommended courses WITH course names
    """

    # Get real student_id
    student_id = student_ids[student_idx]

    # Fetch student row
    student_row = students_df[students_df['student_id'] == student_id].iloc[0]

    print("\n==============================")
    print(f" STUDENT DETAILS (Index: {student_idx})")
    print("==============================")
    print(f"Student ID    : {student_id}")
    print(f"Major         : {student_row['major']}")
    print(f"Year          : {student_row['year']}")
    print(f"GPA           : {student_row['GPA']}")
    print(f"Clubs         : {student_row['clubs']}")
    print()

    # courses they took (from student_course_edges)
    student_courses = student_course[student_course['student_id'] == student_id]['course_id'].tolist()

    if len(student_courses) == 0:
        print("This student has not enrolled in any courses yet.")
        return

    print("=== COURSES STUDENT HAS TAKEN ===")
    for cid in student_courses:
        if cid in course2idx:
            course_name = courses_df[courses_df['course_id'] == cid]['course_name'].values[0]
            print(f"- {course_name} (Course ID: {cid})")
        else:
            print(f"- {cid} (Course ID not found in mapping!)")


    # Get top-K recommended course indexes and scores
    rec_course_idxs, rec_scores = recommend_for_student(student_idx, topk=topk, exclude_known=True)

    print("=============== RECOMMENDED COURSES ===============")
    for idx, score in zip(rec_course_idxs, rec_scores):
        # Convert internal course index → course_id
        course_id = course_ids[idx]
        course_row = courses_df[courses_df['course_id'] == course_id].iloc[0]

        print(f"- {course_row['course_name']}  (Course ID: {course_id})   [Score: {score:.4f}]")

    print("===================================================\n")

# Example:
show_student_and_recommendations(2, topk=3)
