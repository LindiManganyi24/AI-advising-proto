
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.document_reader import load_handbooks


MIN_SCORE = 0.05

VALID_PROGRAMMES = ["DSSB", "DE"]
VALID_COHORTS = ["2025", "2026"]


def applies_to(source, cohort):
    """Check whether a source matches the selected cohort."""

    years = set(
        re.findall(r"(?<!\d)(2025|2026)(?!\d)", source)
    )

    return not years or cohort in years


def identify_source_type(source):
    """Classify university information sources."""

    source_lower = source.lower()

    if "dssb" in source_lower:
        return "DSSB"

    if (
        source_lower.startswith("de_")
        or source_lower.startswith("de overview")
        or "data engineering" in source_lower
    ):
        return "DE"

    if any(term in source_lower for term in [
        "financial",
        "payment",
        "tuition",
        "fees"
    ]):
        return "FINANCE"

    if any(term in source_lower for term in [
        "prospective",
        "admission",
        "masters degree overview",
        "new student"
    ]):
        return "PROSPECTIVE"

    return "GENERAL"


def is_handbook(source):
    """Identify programme handbook documents."""

    return (
        "handbook" in source.lower()
        and identify_source_type(source) in VALID_PROGRAMMES
    )


def identify_question_type(question, student_type):
    """Route questions according to student status and topic."""

    question_lower = question.lower()

    finance_terms = [
        "tuition",
        "payment",
        "financial",
        "scholarship",
        "fees",
        "funding",
        "installment",
        "instalment",
        "afford",
        "financial aid",
        "payment deadline",
        "financial difficulties"
    ]

    if any(term in question_lower for term in finance_terms):
        return "FINANCE"

    if student_type == "prospective":
        return "PROSPECTIVE"

    return "ACADEMIC"


class HandbookSearch:

    def __init__(self, documents):

        self.documents = documents

        if not documents:
            raise ValueError(
                "No readable documents found in data/documents/."
            )

        self.texts = [
            document["text"] for document in documents
        ]

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.texts
        )

    def search(
        self,
        question,
        cohort=None,
        top_k=5,
        allowed_sources=None,
        programme="DSSB",
        student_type="current"
    ):

        if student_type not in ["current", "prospective"]:
            raise ValueError("Select a valid student type.")

        if student_type == "current":

            if cohort not in VALID_COHORTS:
                raise ValueError("Select a valid cohort.")

            if programme not in VALID_PROGRAMMES:
                raise ValueError("Select a valid programme.")

        question_lower = question.lower()
        expanded_question = question

        question_type = identify_question_type(
            question,
            student_type
        )

        # Expand common academic and administrative terms.

        synonyms = {
            "credits": "credit CP ECTS European Credit Transfer System",
            "credit": "credits CP ECTS European Credit Transfer System",
            "graduate": "graduation degree completion",
            "graduation": "graduate degree completion",
            "programme": "program study curriculum structure",
            "mandatory": "compulsory required core essential",
            "components": "modules courses curriculum study plan",
            "requirements": "degree requirements completion rules",
            "structure": "programme curriculum modules semesters",
            "internship": "practical training work placement",
            "thesis": "master thesis dissertation research",
            "capstone": "capstone project final project",
            "elective": "optional mandatory elective specialization track",
            "course": "module subject lecture",
            "prerequisite": "entry requirement recommended knowledge",
            "assessment": "examination exam grading evaluation",
            "exam": "examination assessment written oral",
            "fail": "failed examination retake repeat",
            "workload": "hours learning teaching study",
            "semester": "study semester study plan",
            "tuition": "fees payment financing financial services",
            "payment": "tuition fees deadline financial services",
            "scholarship": "funding financial aid financing",
            "extension": "deadline deferral postponement",
            "career": "employment professional opportunities skills",
            "psychology": "behaviour social science human behaviour",
            "business": "management economics organisations",
            "coding": "programming software computer science",
            "recommend": "learning outcomes skills interests",
            "admission": "application entry requirements eligibility",
            "apply": "application admission requirements",
            "prospective": "future student applicant",
            "compare": "differences programme curriculum overview"
        }

        for word, related_terms in synonyms.items():

            if word in question_lower:
                expanded_question += " " + related_terms

        # Retrieve more evidence for broad questions.

        broad_question_terms = [
            "mandatory components",
            "mandatory modules",
            "core modules",
            "programme structure",
            "program structure",
            "degree requirements",
            "curriculum overview",
            "study structure",
            "graduation requirements",
            "which electives",
            "elective options",
            "recommend",
            "compare",
            "difference between"
        ]

        if any(
            term in question_lower
            for term in broad_question_terms
        ):
            top_k = max(top_k, 10)

        if question_type == "PROSPECTIVE":
            top_k = max(top_k, 10)

        # Convert the question into numerical features.

        question_vector = self.vectorizer.transform(
            [expanded_question]
        )

        similarities = cosine_similarity(
            question_vector,
            self.tfidf_matrix
        ).flatten()

        # Filter sources before ranking them.

        candidate_indices = []

        for i, document in enumerate(self.documents):

            source = document["source"]
            source_type = identify_source_type(source)

            if (
                allowed_sources is not None
                and source not in allowed_sources
            ):
                continue

            # Financial questions use financial sources.

            if question_type == "FINANCE":

                if source_type != "FINANCE":
                    continue

            # Prospective students use programme overviews,
            # admissions information and recent handbooks.

            elif question_type == "PROSPECTIVE":

                if source_type not in [
                    "DSSB",
                    "DE",
                    "PROSPECTIVE",
                    "GENERAL"
                ]:
                    continue

                if not applies_to(source, "2026"):
                    continue

            # Current students use only their own
            # programme and cohort handbook.

            else:

                if source_type != programme:
                    continue

                if not is_handbook(source):
                    continue

                if not applies_to(source, cohort):
                    continue

            candidate_indices.append(i)

        # Rank eligible documents by relevance.

        ranked_indices = sorted(
            candidate_indices,
            key=lambda i: similarities[i],
            reverse=True
        )

        selected_indices = []

        # Identify degree comparison questions.

        comparison_terms = [
            "compare",
            "difference between",
            "which programme",
            "which program",
            "which degree",
            "which course",
            "recommend",
            "best programme",
            "best degree",
            "should i study",
            "should i choose",
            "suitable for me",
            "better for me",
            "career goals",
            "what should i study"
        ]

        is_comparison = (
            question_type == "PROSPECTIVE"
            and any(
                term in question_lower
                for term in comparison_terms
            )
        )

        # For degree comparisons, retrieve evidence
        # from both programmes when relevant.

        if is_comparison:

            for source_type in ["DSSB", "DE"]:

                programme_indices = [
                    i for i in ranked_indices
                    if identify_source_type(
                        self.documents[i]["source"]
                    ) == source_type
                    and similarities[i] > MIN_SCORE
                ]

                selected_indices.extend(
                    programme_indices[:3]
                )

        # Fill remaining positions with relevant results.

        for index in ranked_indices:

            if len(selected_indices) >= top_k:
                break

            if (
                index not in selected_indices
                and similarities[index] > MIN_SCORE
            ):
                selected_indices.append(index)

        # Prepare results for the AI answer generator.

        results = []

        for index in selected_indices:

            result = self.documents[index].copy()

            result["similarity"] = round(
                float(similarities[index]), 4
            )

            result["source_type"] = identify_source_type(
                result["source"]
            )

            result["question_type"] = question_type
            result["student_type"] = student_type

            result["programme"] = (
                programme
                if student_type == "current"
                else None
            )

            result["cohort"] = (
                cohort
                if student_type == "current"
                else None
            )

            result["location_type"] = (
                "PDF page"
                if isinstance(result["page"], int)
                else "Website section"
            )

            results.append(result)

        return results
