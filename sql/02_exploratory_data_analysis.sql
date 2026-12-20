USE german_labour_market;


-- 1. Dataset overview and data quality
SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT region) AS total_regions,
    COUNT(DISTINCT report_month) AS total_months,
    MIN(report_month) AS first_month,
    MAX(report_month) AS last_month,
    COUNT(*) - COUNT(unemployment_rate_all_civilian_pct)
        AS missing_unemployment_rates
FROM unemployment_monthly;


-- 2. Latest unemployment statistics for Germany
SELECT
    report_month,
    unemployed_count,
    unemployment_rate_all_civilian_pct
FROM unemployment_monthly
WHERE region = 'Deutschland'
ORDER BY report_month DESC
LIMIT 1;


-- 3. Federal state unemployment rankings
SELECT
    region,
    unemployed_count,
    unemployment_rate_all_civilian_pct,
    DENSE_RANK() OVER (
        ORDER BY unemployment_rate_all_civilian_pct DESC
    ) AS unemployment_rank
FROM unemployment_monthly
WHERE region_type = 'state'
AND report_month = (
    SELECT MAX(report_month)
    FROM unemployment_monthly
)
ORDER BY unemployment_rank;


-- 4. Annual unemployment trends in Germany
SELECT
    YEAR(report_month) AS year,
    ROUND(AVG(unemployed_count), 0)
        AS average_monthly_unemployed,
    ROUND(AVG(unemployment_rate_all_civilian_pct), 2)
        AS average_monthly_unemployment_rate
FROM unemployment_monthly
WHERE region = 'Deutschland'
GROUP BY YEAR(report_month)
HAVING COUNT(*) = 12
    AND COUNT(unemployment_rate_all_civilian_pct) = 12
ORDER BY year;


-- 5. East and West Germany comparison
SELECT
    report_month,
    region,
    unemployed_count,
    unemployment_rate_all_civilian_pct
FROM unemployment_monthly
WHERE region IN ('Ostdeutschland', 'Westdeutschland')
AND report_month = (
    SELECT MAX(report_month)
    FROM unemployment_monthly
);


-- 6. Year-over-year unemployment change by state
WITH latest_month AS (
    SELECT MAX(report_month) AS report_month
    FROM unemployment_monthly
)
SELECT
    current_data.region,
    previous_data.unemployed_count AS previous_year,
    current_data.unemployed_count AS current_year,
    ROUND(
        100.0 * (
            CAST(current_data.unemployed_count AS SIGNED)
            - CAST(previous_data.unemployed_count AS SIGNED)
        ) / NULLIF(previous_data.unemployed_count, 0),
        2
    ) AS yoy_change_pct
FROM unemployment_monthly AS current_data
JOIN unemployment_monthly AS previous_data
    ON current_data.region = previous_data.region
    AND previous_data.report_month =
        DATE_SUB(current_data.report_month, INTERVAL 1 YEAR)
JOIN latest_month
    ON current_data.report_month = latest_month.report_month
WHERE current_data.region_type = 'state'
ORDER BY yoy_change_pct DESC;


-- 7. Twelve-month rolling average unemployment
SELECT
    report_month,
    unemployed_count,
    CASE
        WHEN COUNT(*) OVER (
            ORDER BY report_month
            ROWS BETWEEN 11 PRECEDING AND CURRENT ROW
        ) = 12
        THEN ROUND(
            AVG(unemployed_count) OVER (
                ORDER BY report_month
                ROWS BETWEEN 11 PRECEDING AND CURRENT ROW
            ), 0
        )
    END AS rolling_12_month_average
FROM unemployment_monthly
WHERE region = 'Deutschland'
ORDER BY report_month;