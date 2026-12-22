use crate::config::ModelConfig;
use crate::models::svm::SVMClassifier;

pub fn build_model(config: ModelConfig) -> SVMClassifier {
    SVMClassifier::new(config)
}
