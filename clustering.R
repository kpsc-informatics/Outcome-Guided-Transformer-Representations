################################################################################
## Sample R Script for Phenotyping Analysis via K-Means Clustering            ##
################################################################################

# Load required libraries
library(dplyr)
library(caret)
library(haven)
library(cluster)
library(pROC)

# Global parameters
site_id <- 'Sample_Site'
k_clusters <- 3

# Load raw cohort dataset (Replace with your local data path)
cohort_data <- read_sas("cohort_data.sas7bdat")

################################################################################
##                          1. Data Preparation                               ##
################################################################################

# Binary variables -> Standardize to numeric 0/1
cohort_data$binary_var <- ifelse(cohort_data$binary_var == "Condition", 1, 0)

# Multi-class categorical variables -> Convert to factor for encoding
cohort_data$multiclass_var <- as.factor(as.numeric(cohort_data$multiclass_var))

# Construct matrix: Exclude unencoded features and generate one-hot encoded dummy variables
# Note: Covariates excluded from final model adjustments should be omitted here
cols_to_remove <- c("multiclass_var", "excluded_covariate_1") 
encoded_metadata <- data.frame(model.matrix(~ multiclass_var - 1, data = cohort_data))

cohort_processed <- cbind(cohort_data[, !(names(cohort_data) %in% cols_to_remove)], 
                          encoded_metadata)

# Log-transform highly sparse/skewed count metrics to normalize distribution
cohort_processed <- cohort_processed %>%
  mutate(across(ends_with("_count_placeholder"), log1p))

# Log-transform highly skewed continuous biomarkers/laboratory values
cohort_processed$skewed_continuous_var <- log1p(cohort_processed$skewed_continuous_var)

################################################################################
##               2. Data Stratification & Standardization                     ##
################################################################################

# Partition data into discovery (training) vs. target validation (testing) sites
train_data <- cohort_processed[which(cohort_data$site_id != site_id), ]
test_data  <- cohort_processed[which(cohort_data$site_id == site_id), ]

# Center and scale feature data based strictly on the training partition matrix
X_train_scaled <- scale(train_data)

# Extract center/scale parameters to eliminate data leakage into the test set
train_center <- attr(X_train_scaled, "scaled:center")
train_scale  <- attr(X_train_scaled, "scaled:scale")

X_test_scaled  <- scale(test_data, center = train_center, scale = train_scale)

################################################################################
##                            3. K-Means Clustering                           ##
################################################################################

set.seed(1001) 
k_solution <- kmeans(X_train_scaled, centers = k_clusters, nstart = 25)

# Assign cluster membership vector back to training group
train_data$cluster <- k_solution$cluster

# Mapping function to project validation dataset onto established training cluster centers
predict_kmeans <- function(new_data, kmeans_object) {
  centers <- kmeans_object$centers
  # Calculate Euclidean distance metric between observations and cluster centroids
  distances <- apply(new_data, 1, function(x) {
    apply(centers, 1, function(c) sum((x - c)^2))
  })
  # Assign to closest centroid profile
  apply(distances, 2, which.min)
}

# Project validation cluster assignments
test_data$cluster <- predict_kmeans(X_test_scaled, k_solution)
test_data$cluster <- as.factor(test_data$cluster)

################################################################################
##                          4. Export Results Vector                          ##
################################################################################

external_cluster_assignment <- data.frame(site_id = test_data$site_id,
                                          Patient_ID = test_data$Patient_ID,
                                          Event_Date = test_data$Event_Date,
                                          outcome = test_data$outcome,
                                          cluster = test_data$cluster)

# Save standardized export table (Replace path placeholder with your safe local output directory)
write.csv(external_cluster_assignment, 
          file = paste0("path/to/your/file.csv"), 
          row.names = FALSE)
