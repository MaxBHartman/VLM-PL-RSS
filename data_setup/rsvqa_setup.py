"""
This file preprocesses the RSVQA-LR Dataset. This file assumes the following format of the dataset:

Top level directory: data/RSVQA (all below are inside this directory)
images: Images_LR
answers: all_answers.json
questions: all_questions.json
"""

import pandas as pd

def rsvqa_setup():
    top_level_path = "data/RSVQA/"
    image_path = top_level_path + "Images_LR" # Currently unused
    all_answers_path = top_level_path + "all_answers.json"
    all_questions_path = top_level_path + "all_questions.json"
    qna_path = top_level_path + "qna.csv"

    # Load JSON files (they have nested structure: {"answers": [...]} and {"questions": [...]})
    answers_raw = pd.read_json(all_answers_path)
    questions_raw = pd.read_json(all_questions_path)
    
    # Extract lists and convert to DataFrames
    answers_df = pd.DataFrame(answers_raw['answers'].tolist())
    questions_df = pd.DataFrame(questions_raw['questions'].tolist())
    
    qna = pd.merge(
        questions_df, 
        answers_df[['id', 'answer']], 
        on='id', 
        how='inner'
    )
    def get_answer_type(row):
        if row["answer"].lower() == "yes" or row["answer"].lower() == "no":
            return "TF"
        elif row["answer"].isdigit():
            return "Numeric"
        else:
            return "Other"

    qna['answer_type'] = qna.apply(get_answer_type, axis=1)
    
    qna.to_csv(qna_path)


if __name__ == "__main__":
    df = rsvqa_setup()

