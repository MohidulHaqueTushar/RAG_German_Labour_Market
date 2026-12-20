CREATE DATABASE IF NOT EXISTS german_labour_market
CHARACTER SET utf8mb4
COLLATE utf8mb4_unicode_ci;

USE german_labour_market;

CREATE TABLE IF NOT EXISTS unemployment_monthly (
    report_month DATE NOT NULL,
    region VARCHAR(50) NOT NULL,
    region_type VARCHAR(20) NOT NULL,
    unemployed_count INT UNSIGNED NOT NULL,
    unemployment_rate_all_civilian_pct DECIMAL(5,2),
    unemployment_rate_dependent_civilian_pct DECIMAL(5,2),

    PRIMARY KEY (report_month, region),
    INDEX idx_region (region)
);