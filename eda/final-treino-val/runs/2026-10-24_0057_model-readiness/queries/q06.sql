-- q06: sociodemografico1 x sociodemografico2: counts, age range and death rate (checks whether flag 2 is restricted to one group / an age window)
-- basis: full
SELECT sociodemografico1, sociodemografico2, count(*) AS n, min(sociodemografico3) AS min_age, median(sociodemografico3) AS median_age, max(sociodemografico3) AS max_age, 100.0 * avg(DESFECHO) AS death_rate_pct FROM s1 GROUP BY sociodemografico1, sociodemografico2 ORDER BY sociodemografico1, sociodemografico2;
