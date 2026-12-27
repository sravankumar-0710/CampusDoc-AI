"""Generate a realistic 44-page sample university curriculum PDF for testing.

Why?
If you want to demo or smoke-test CampusDoc AI immediately before downloading
a real university PDF, running `python -m src.sample_pdf` creates a structured,
multi-section 44-page **B.Tech AI & Data Science Handbook (2025-2029)** PDF in
`sample_docs/` with:
- Exact page-numbered academic regulations, attendance rules, exam policies
- 8 full semesters of courses, codes, credits, prerequisites, and syllabi
- Deliberately omitted topics (hostel fees, bus routes, canteen prices,
  placement salary packages) so unanswerable tests work out of the box.

NOTE: For your official assignment submission, replace or supplement this with
a real public 40+ page university handbook/curriculum PDF.
"""

from __future__ import annotations

from pathlib import Path

from .config import SAMPLE_DOCS_DIR

SEMESTER_COURSES = [
    (
        1,
        [
            ("MA101", "Engineering Mathematics I", 4, "3-1-0", "Calculus, linear algebra, matrices, eigenvalues, vector spaces."),
            ("CS101", "Programming Fundamentals in C", 4, "3-0-2", "Variables, pointers, functions, memory layout, file I/O."),
            ("PH101", "Applied Physics", 3, "3-0-0", "Optics, semiconductors, quantum basics, laser systems."),
            ("EE101", "Basic Electrical Engineering", 3, "2-0-2", "DC/AC circuits, transformers, logic relays, safety."),
            ("HS101", "Technical Communication", 2, "2-0-0", "Academic writing, presentations, citation standards."),
        ],
    ),
    (
        2,
        [
            ("MA102", "Probability and Statistics", 4, "3-1-0", "Distributions, Bayes theorem, hypothesis testing, regression."),
            ("CS102", "Python for Data Science", 4, "3-0-2", "Data structures, NumPy, Pandas, visualization, scripting."),
            ("EC102", "Digital Logic Design", 3, "3-0-0", "Boolean algebra, combinational circuits, flip-flops, counters."),
            ("CS104", "Discrete Mathematics", 3, "3-0-0", "Sets, graphs, combinatorics, propositional logic, proofs."),
            ("HS102", "Environmental Studies", 2, "2-0-0", "Sustainability, climate policy, green computing impact."),
        ],
    ),
    (
        3,
        [
            ("CS201", "Data Structures and Algorithms", 4, "3-0-2", "Trees, graphs, heaps, dynamic programming, complexity analysis."),
            ("CS203", "Database Management Systems", 4, "3-0-2", "ER modeling, SQL, normalization, indexing, ACID transactions."),
            ("AI201", "Foundations of Artificial Intelligence", 3, "3-0-0", "Search algorithms, heuristics, CSPs, adversarial games, logic."),
            ("MA201", "Linear Algebra for Machine Learning", 3, "3-0-0", "SVD, PCA math, orthogonality, positive definite matrices."),
            ("CS205", "Computer Organization", 3, "3-0-0", "Instruction sets, pipelining, cache hierarchy, memory mapping."),
        ],
    ),
    (
        4,
        [
            ("AI202", "Machine Learning I", 4, "3-0-2", "Supervised learning, SVMs, decision trees, ensembles, evaluation."),
            ("CS202", "Operating Systems", 4, "3-0-2", "Processes, scheduling, deadlocks, virtual memory, file systems."),
            ("CS204", "Design and Analysis of Algorithms", 3, "3-0-0", "Greedy, divide-and-conquer, NP-completeness, approximation."),
            ("DS202", "Data Wrangling and Exploratory Analysis", 3, "2-0-2", "Missing data, feature scaling, outlier analysis, storytelling."),
            ("HS202", "Ethics in Computing and AI", 2, "2-0-0", "Bias, fairness, privacy, algorithmic accountability, consent."),
        ],
    ),
    (
        5,
        [
            ("AI301", "Deep Learning", 4, "3-0-2", "Neural networks, backpropagation, CNNs, RNNs, regularization."),
            ("DS301", "Big Data Systems", 4, "3-0-2", "Distributed storage, MapReduce, Spark DataFrames, streaming."),
            ("AI303", "Natural Language Processing", 3, "3-0-0", "Tokenization, embeddings, transformers, RAG, evaluation."),
            ("CS301", "Computer Networks", 3, "3-0-0", "TCP/IP, HTTP, DNS, routing protocols, socket programming."),
            ("PE301", "Program Elective I", 3, "3-0-0", "Select from Robotics, Time-Series Analysis, or Edge Computing."),
        ],
    ),
    (
        6,
        [
            ("AI302", "Large Language Models and Retrieval", 4, "3-0-2", "Transformers, fine-tuning, vector search, hallucination checks."),
            ("AI304", "Computer Vision", 4, "3-0-2", "Filtering, feature detection, object detection, segmentation."),
            ("DS302", "MLOps and Model Deployment", 3, "2-0-2", "CI/CD, model registries, Docker, monitoring, drift alerts."),
            ("CS302", "Software Engineering", 3, "3-0-0", "Agile sprints, testing, version control, architecture patterns."),
            ("PE302", "Program Elective II", 3, "3-0-0", "Select from Federated Learning, Health AI, or Cloud Systems."),
        ],
    ),
    (
        7,
        [
            ("AI401", "Reinforcement Learning", 4, "3-0-2", "MDPs, Q-learning, policy gradients, exploration trade-offs."),
            ("AI403", "Explainable and Trustworthy AI", 3, "3-0-0", "SHAP, LIME, robustness testing, safety evaluation audits."),
            ("PR401", "Capstone Project Phase I", 6, "0-0-12", "Problem scoping, literature review, prototype, baseline metrics."),
            ("PE401", "Program Elective III", 3, "3-0-0", "Select from Quantum ML, Speech Processing, or Graph NNs."),
        ],
    ),
    (
        8,
        [
            ("PR402", "Capstone Project Phase II", 10, "0-0-20", "Full deployment, ablation study, thesis defense, documentation."),
            ("IN402", "Industrial Internship / Research Track", 4, "0-0-8", "12-week supervised placement with mentor assessment report."),
            ("HS402", "Innovation and Entrepreneurship", 2, "2-0-0", "Product validation, IP basics, pitch preparation, unit economics."),
        ],
    ),
]


def generate_sample_pdf(output_path: Path | None = None) -> Path:
    """Create a 44-page structured sample PDF using reportlab."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        from reportlab.lib import colors
    except ImportError as exc:
        raise ImportError(
            "reportlab is required to generate the sample PDF. Install with: pip install reportlab"
        ) from exc

    SAMPLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    target = Path(output_path) if output_path else SAMPLE_DOCS_DIR / "AI_DS_Academic_Handbook_Sample.pdf"

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleBig", parent=styles["Title"], fontSize=22, spaceAfter=18)
    h1_style = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontSize=15, spaceBefore=6, spaceAfter=10)
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=6)
    body_style = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=10.5, leading=15, spaceAfter=8)

    story: list = []

    def add_page_header(title: str, subtitle: str = "") -> None:
        story.append(Paragraph(title, h1_style))
        if subtitle:
            story.append(Paragraph(subtitle, h2_style))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(0.75 * inch, 0.45 * inch, "Sample Academic Handbook (Illustrative Demo Data)")
        canvas.drawRightString(7.75 * inch, 0.45 * inch, f"Page {doc.page}")
        canvas.restoreState()

    # Page 1: Cover
    story.append(Spacer(1, 2.2 * inch))
    story.append(Paragraph("School of Computing & Data Science", styles["Heading2"]))
    story.append(Paragraph("B.Tech in Artificial Intelligence & Data Science", title_style))
    story.append(Paragraph("Academic Handbook, Regulations & Curriculum (2025–2029)", styles["Heading3"]))
    story.append(Spacer(1, 0.6 * inch))
    story.append(Paragraph("Document Code: SCDS-HB-2025-V2", body_style))
    story.append(Paragraph("Effective Date: July 1, 2025", body_style))
    story.append(Paragraph("NOTE: Illustrative synthetic handbook created for local RAG testing only.", body_style))
    story.append(PageBreak())

    # Page 2: Table of Contents
    add_page_header("Table of Contents")
    toc_rows = [
        ["Section", "Description", "Page"],
        ["1", "Program Overview & Graduation Credits", "3"],
        ["2", "Academic Calendar & Semester Structure", "4"],
        ["3", "Attendance Policy & Condonation Rules", "5"],
        ["4", "Examination Guidelines & Assessment Weights", "6"],
        ["5", "Grading Scale, SGPA & CGPA Formula", "7"],
        ["6", "Supplementary Exams & Re-evaluation", "8"],
        ["7", "Academic Integrity & Malpractice Policy", "9"],
        ["8", "Semester-wise Course Structure (Sem 1–8)", "10–17"],
        ["9", "Detailed Course Syllabus Summaries", "18–41"],
        ["10", "Capstone Project & Internship Guidelines", "42–43"],
        ["11", "Student Support & Office Hours", "44"],
    ]
    tbl = Table(toc_rows, colWidths=[0.8 * inch, 4.7 * inch, 0.9 * inch])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(tbl)
    story.append(PageBreak())

    # Pages 3-9: Regulations
    regulations = [
        (
            "1. Program Overview & Graduation Credits",
            [
                "The B.Tech in Artificial Intelligence and Data Science is a four-year, eight-semester full-time undergraduate program requiring a total of 131 credits for graduation.",
                "Program Educational Objectives: Graduates are expected to design reliable data-driven systems, apply mathematical rigor to machine learning problems, respect user privacy, and communicate technical findings transparently.",
                "Credit Definition (L-T-P): One lecture hour per week equals 1 credit, one tutorial hour per week equals 1 credit, and two laboratory hours per week equal 1 credit.",
                "Minimum Duration: 4 academic years (8 semesters). Maximum Permitted Duration: 6 academic years (12 semesters) including any approved medical or academic break.",
                "Honors Designation: Students achieving a cumulative CGPA of 8.75 or higher with zero active backlogs and an approved research track in Semester 8 receive 'First Class with Distinction'.",
            ],
        ),
        (
            "2. Academic Calendar & Semester Structure",
            [
                "Odd Semesters (1, 3, 5, 7) normally run from August 1 to December 15, comprising 15 teaching weeks, 1 revision week, and 2 examination weeks.",
                "Even Semesters (2, 4, 6, 8) normally run from January 10 to May 25, with identical instructional length.",
                "Course Registration Window: Students must finalize elective choices during the first 10 calendar days of each semester. Late registration incurs an administrative review by the Faculty Advisor.",
                "Add/Drop Deadline: Core subjects cannot be dropped. Program electives may be switched up to the end of Week 2 of instruction without transcript annotation.",
                "Minimum Credit Load: 14 credits per regular semester (except Semester 8). Maximum Credit Load: 24 credits per semester, subject to CGPA >= 7.50 for overload requests.",
            ],
        ),
        (
            "3. Attendance Policy & Condonation Rules",
            [
                "Rule 3.1 — Standard Requirement: Every student must maintain a minimum of 75% attendance separately in each theory and laboratory course to be eligible for the End-Semester Examination.",
                "Rule 3.2 — Medical Condonation: Students whose attendance falls between 65% and 74.9% due to documented medical hospitalization or official university representation may apply for condonation. Applications must be submitted within 5 working days of resuming classes, accompanied by a registered medical certificate.",
                "Rule 3.3 — Condonation Limit: Attendance condonation may be granted at most twice during the entire four-year program and never below 65%.",
                "Rule 3.4 — Detention: Students below 65% attendance in any course are detained (Grade 'DT') and must re-register for that course in a subsequent offering.",
                "Rule 3.5 — Biometric & Roster Audit: Attendance summaries are published on the portal at Week 5, Week 10, and Week 15. Discrepancies must be reported to the course instructor within 3 working days.",
            ],
        ),
        (
            "4. Examination Guidelines & Assessment Weights",
            [
                "Theory Course Evaluation: Continuous Internal Assessment (CIA) accounts for 40% and the End-Semester Examination (ESE) accounts for 60% of the final mark.",
                "CIA Breakdown (40%): Mid-Semester Test (20%), Quizzes / Pop Tests (10%), Assignments or Mini-Project (10%).",
                "Laboratory Course Evaluation: Weekly lab execution and viva (50%), Lab record and reproducibility notebook (20%), End-Semester practical exam (30%).",
                "Passing Criteria: A student must score at least 35% in the End-Semester Examination AND at least 40% combined overall (CIA + ESE) to pass a theory course.",
                "Exam Hall Rules: Students must arrive 15 minutes before start time with their university ID card. No entry is allowed 30 minutes after the exam begins. Programmable smartwatches, mobile phones, and unauthorized notes are strictly prohibited.",
            ],
        ),
        (
            "5. Grading Scale, SGPA & CGPA Formula",
            [
                "Absolute / Relative Letter Grading Scale (10-point system): O (Outstanding) = 10 (90–100%), A+ = 9 (80–89%), A = 8 (70–79%), B+ = 7 (60–69%), B = 6 (50–59%), C = 5 (45–49%), P (Pass) = 4 (40–44%), F (Fail) = 0 (below 40%), DT (Detained) = 0, I (Incomplete) = deferred.",
                "SGPA Formula: Sum(Course Credits × Grade Points) divided by Sum(Total Credits Attempted in the Semester).",
                "CGPA Formula: Sum(Course Credits × Grade Points across all semesters completed) divided by Sum(Total Credits Completed, retaining only the highest grade for repeated courses).",
                "Good Academic Standing: Students must maintain a minimum CGPA of 5.00 after Semester 2. Those below 5.00 are placed on Academic Probation and assigned a faculty mentor.",
            ],
        ),
        (
            "6. Supplementary Exams & Re-evaluation",
            [
                "Supplementary Examinations: Students earning Grade 'F' (not 'DT') may sit for a supplementary examination held within 30 days of result declaration. The maximum grade awarded after passing a supplementary exam is 'B' (6 grade points).",
                "Grade Improvement: Students with Grade 'P' or 'C' may apply to retake a theory course once in the next matching semester to improve their grade, provided they hold fewer than 3 active backlogs.",
                "Answer Script Viewing: Students may request digital access to evaluated ESE answer scripts within 7 working days of publication.",
                "Re-evaluation Rule: If the re-evaluation score differs from the original score by more than 10% of maximum marks, the script is referred to a third independent examiner and the revised mark becomes final.",
            ],
        ),
        (
            "7. Academic Integrity & Malpractice Policy",
            [
                "Plagiarism Threshold: Capstone reports, research summaries, and lab write-ups must show less than 15% similarity (excluding properly cited quotations and bibliography).",
                "Code Attribution: Reusing open-source libraries is permitted when documented in a README or comment header. Copying another student's repository or exam code is treated as severe malpractice.",
                "AI Usage Policy in Coursework: Unless prohibited by an instructor for a specific assessment, students using generative AI tools to brainstorm or debug must disclose the tool name and usage purpose in an appendix.",
                "Disciplinary Penalties: Category 1 (minor unauthorized material): zero in that exam paper. Category 2 (copying/impersonation): cancellation of the entire semester examination and one-semester suspension.",
            ],
        ),
    ]
    for title, paras in regulations:
        add_page_header(title)
        for p in paras:
            story.append(Paragraph(p, body_style))
        story.append(PageBreak())

    # Pages 10-17: Semester-wise course structure
    for sem, courses in SEMESTER_COURSES:
        add_page_header(f"8.{sem} Semester {sem} — Course Structure")
        rows = [["Code", "Course Title", "Credits", "L-T-P", "Key Topics"]]
        total_cr = 0
        for code, name, cr, ltp, topics in courses:
            total_cr += cr
            rows.append([code, name, str(cr), ltp, topics])
        rows.append(["", "Total Semester Credits", str(total_cr), "", ""])
        tbl = Table(rows, colWidths=[0.85 * inch, 2.0 * inch, 0.65 * inch, 0.7 * inch, 2.3 * inch])
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#f3f4f6")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 0.25 * inch))
        story.append(Paragraph(
            f"Note: Semester {sem} carries {total_cr} total credits. Students should verify prerequisite completion before registering for core laboratory courses.",
            body_style,
        ))
        story.append(PageBreak())

    # Pages 18-41: 24 Detailed Course Syllabus Summaries (1 page each -> exact page references!)
    detailed_courses = []
    for sem, courses in SEMESTER_COURSES:
        for code, name, cr, ltp, topics in courses:
            detailed_courses.append((sem, code, name, cr, ltp, topics))
    # Take first 24 core courses for pages 18..41
    for idx, (sem, code, name, cr, ltp, topics) in enumerate(detailed_courses[:24]):
        add_page_header(f"{code}: {name}", f"Semester {sem} · {cr} Credits · L-T-P: {ltp}")
        story.append(Paragraph(f"<b>Course Overview:</b> {topics}", body_style))
        story.append(Paragraph("<b>Unit 1 — Foundations:</b> Core terminology, problem formulation, motivation in AI/DS workflows, and historical context.", body_style))
        story.append(Paragraph("<b>Unit 2 — Core Theory & Methods:</b> Mathematical derivation, algorithmic steps, complexity trade-offs, and canonical examples.", body_style))
        story.append(Paragraph("<b>Unit 3 — Practical Implementation:</b> Hands-on experiments, debugging strategies, benchmarking latency and accuracy on real datasets.", body_style))
        story.append(Paragraph("<b>Unit 4 — Evaluation & Failure Analysis:</b> Quantitative metrics, ablation testing, edge cases, interpretability, and reproducibility.", body_style))
        story.append(Paragraph("<b>Unit 5 — Applied Case Study:</b> Domain application in healthcare, education, engineering, or policy with ethical safeguards.", body_style))
        story.append(Paragraph(
            f"<b>Assessment Policy:</b> Follows Section 4 guidelines (CIA 40% / ESE 60% for theory; continuous evaluation for lab components). Minimum attendance required: 75% (Rule 3.1). Course Coordinator Reference Code: COORD-{code}.",
            body_style,
        ))
        if code == "CS201":
            story.append(Paragraph("<b>Special Prerequisite Note:</b> Completion of CS101 (Programming Fundamentals in C) and CS104 (Discrete Mathematics) is mandatory before taking CS201.", body_style))
        if code == "AI202":
            story.append(Paragraph("<b>Special Prerequisite Note:</b> MA102 (Probability and Statistics) and MA201 (Linear Algebra for Machine Learning) are recommended prerequisites.", body_style))
        if code == "AI303":
            story.append(Paragraph("<b>Special Lab Highlight:</b> Students build a local Retrieval-Augmented Generation (RAG) system using small language models (<4B parameters), vector databases, citation grounding, and hallucination evaluation.", body_style))
        story.append(PageBreak())

    # Page 42: Capstone Project Guidelines
    add_page_header("10.1 Capstone Project Guidelines (PR401 & PR402)")
    for p in [
        "Team Size: Projects may be completed individually or in teams of up to 3 students with clearly documented individual contributions.",
        "Proposal Deadline: Phase I proposals must be submitted by Week 3 of Semester 7 and approved by a two-member faculty committee.",
        "Milestone Reviews: Review 1 (Week 6, 20%): literature survey and baseline plan. Review 2 (Week 12, 30%): working prototype. Final Defense (Week 15, 50%): complete evaluation and thesis.",
        "Reproducibility Requirement: Every capstone must submit a Git repository containing a README, environment specification, dataset attribution, and repeatable evaluation scripts.",
    ]:
        story.append(Paragraph(p, body_style))
    story.append(PageBreak())

    # Page 43: Internship Guidelines
    add_page_header("10.2 Industrial Internship & Research Track (IN402)")
    for p in [
        "Duration: Minimum 12 consecutive weeks during Semester 8 or the preceding summer term (with prior department approval).",
        "Supervision: Each student is assigned both an Industry Mentor and an Internal Faculty Mentor.",
        "Deliverables: Bi-weekly progress logs, supervisor evaluation rubric (40%), final technical report (30%), and oral presentation (30%).",
        "Confidentiality: If an employer requires an NDA, students must submit a redacted methodology report approved by both mentors.",
    ]:
        story.append(Paragraph(p, body_style))
    story.append(PageBreak())

    # Page 44: Student Support & Office Hours
    add_page_header("11. Student Support, Advising & Office Hours")
    for p in [
        "Academic Advising Desk: Room AB-204, Monday to Friday, 10:00 AM to 4:00 PM.",
        "Examination Cell Inquiries: examcell@example-university.edu (illustrative placeholder email).",
        "Faculty Advisor Role: Each cohort of 25 students is assigned a Faculty Advisor for course selection, probation support, and attendance condonation review.",
        "Accessibility Accommodations: Students requiring extra examination time or assistive tools must register documentation with the Student Welfare Office at least 15 days prior to examinations.",
        "End of Handbook — Notice: This document intentionally covers academic regulations and curriculum only. Non-academic administrative items are issued in separate circulars.",
    ]:
        story.append(Paragraph(p, body_style))

    doc = SimpleDocTemplate(
        str(target),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title="B.Tech AI & Data Science Academic Handbook (Sample)",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return target


if __name__ == "__main__":
    path = generate_sample_pdf()
    print(f"Generated sample PDF: {path}")
