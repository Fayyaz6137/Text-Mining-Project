from configs.config_logger import setup_logging, print_log, log_calls
from colorama import Fore, Style, init
from configs.config_paths_and_params import DEBUG_SWITCH


@log_calls()
def main():
    # ------------------- 1. Setup Directories ------------------------------- #
    from configs import config_dirs
    config_dirs.config_dirs_main()

    # ------------------- 2. Data Load Clean and Split  ---------------------- #
    from src.data import load_clean_split
    load_clean_split.data_load_clean_split()

    # ------------------- 3.EDA ---------------------------------------------- #
    from src.data import exp_data_analysis
    exp_data_analysis.eda()

    # ------------------- 4. Pre-Processing Data ----------------------------- #
    from src import pre_process
    pre_process.pre_processing()

    # ------------------- 5. Models Training --------------------------------- #
    from src import models_training
    models_training.models_training_main()

    # ------------------- 6. Sentence Embedding ------------------------------ #
    from src import sentence_embedding_CPU

    sentence_embedding_CPU.generate_embeddings_CPU()  # --- CPU ~30 mins ----- #

    '''
    _________________________________________________
    NOTE: For Faster Processing run               |
    "src/sentence_embeddings_GPU.ipynb"             |
    on Google COLABS with the required              | # --- GPU ~2 mins ------ #
    input files and copied the output               |
    files from Gdrive to data/processed/            |
    _________________________________________________
    '''

    # ------------------- 7. Classification--------------------------------- #

    # ------ 7.1 Model Selection ------------ #
    from src.classification import classification_model_selection
    classification_model_selection.model_selection_main()

    # ------ 7.2 Finetuning Distilroberta --- #

    '''
    _________________________________________________
    NOTE: For Faster Processing run               |
    "src/classification/                            |
    classification_finetune_distilroberta_GPU       |
    .ipynb"                                         | # --- GPU ~2 mins ------ #
    on Google COLABS with the required              | 
    input files and copied the output               |
    files from Gdrive to data/processed/            |
    _________________________________________________
    '''

    # ------ 7.3 Evaluation ----------------- #
    from src.classification import classification_evaluation
    classification_evaluation.classification_evaluation_main()

    # ------------------- 8. Topic Modeling--------------------------------- #

    # ------ 8.1 LDA and NMF ---------------- #
    from src.topic_modeling import lda_nmf
    lda_nmf.ldf_nmf_main()

    # ------ 8.2 Bertopic ------------------- #

    '''
    _________________________________________________
    NOTE: For Faster Processing run               |
    "src/topic_modeling/topic_modeling_GPU.ipynb"   |
    on Google COLABS with the required              | # --- GPU ~2 mins ------ #
    input files and copied the output               |
    files from Gdrive to data/processed/            |
    _________________________________________________
    '''

    # ------ 8.3 Evaluation ------------------- #
    from src.topic_modeling import topic_evaluation
    topic_evaluation.topic_evaluation_main()


if __name__ == "__main__":
    setup_logging()
    main()
