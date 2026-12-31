-- ShopFunnel | 01_sessions.sql
-- Builds one row per user session from the GA4 Google Merchandise Store sample.
-- Uses CTEs, UNNEST of nested event parameters, and window functions
-- (ROW_NUMBER for purchase de-duplication and for each user's session number).

WITH events AS (
  SELECT
    user_pseudo_id,
    (SELECT value.int_value FROM UNNEST(event_params) WHERE key = 'ga_session_id') AS session_id,
    event_timestamp,
    PARSE_DATE('%Y%m%d', event_date) AS event_dt,
    event_name,
    device.category AS device,
    geo.country AS country,
    traffic_source.medium AS medium,
    ecommerce.transaction_id AS transaction_id,
    ecommerce.purchase_revenue_in_usd AS revenue
  FROM `bigquery-public-data.ga4_obfuscated_sample_ecommerce.events_*`
),

-- Keep only the first purchase event for each transaction (the sample has duplicates)
purchases AS (
  SELECT user_pseudo_id, session_id, revenue
  FROM (
    SELECT
      user_pseudo_id, session_id, transaction_id, revenue,
      ROW_NUMBER() OVER (PARTITION BY transaction_id ORDER BY event_timestamp) AS rn
    FROM events
    WHERE event_name = 'purchase'
      AND transaction_id IS NOT NULL
      AND transaction_id != '(not set)'
  )
  WHERE rn = 1
),

purchase_by_session AS (
  SELECT user_pseudo_id, session_id,
         COUNT(*) AS transactions,
         SUM(IFNULL(revenue, 0)) AS revenue
  FROM purchases
  GROUP BY user_pseudo_id, session_id
),

sessions AS (
  SELECT
    user_pseudo_id,
    session_id,
    MIN(event_timestamp) AS session_start_ts,
    MIN(event_dt) AS session_date,
    ANY_VALUE(device) AS device,
    ANY_VALUE(country) AS country,
    ANY_VALUE(medium) AS medium,
    COUNTIF(event_name = 'page_view') AS page_views,
    COUNTIF(event_name = 'view_item') AS item_views,
    MAX(IF(event_name = 'view_item', 1, 0)) AS viewed_item,
    MAX(IF(event_name = 'add_to_cart', 1, 0)) AS added_to_cart,
    MAX(IF(event_name = 'begin_checkout', 1, 0)) AS began_checkout,
    MAX(IF(event_name = 'add_payment_info', 1, 0)) AS added_payment
  FROM events
  WHERE session_id IS NOT NULL
  GROUP BY user_pseudo_id, session_id
)

SELECT
  s.user_pseudo_id,
  s.session_id,
  s.session_date,
  ROW_NUMBER() OVER (PARTITION BY s.user_pseudo_id ORDER BY s.session_start_ts) AS session_number,
  s.device,
  s.country,
  s.medium,
  s.page_views,
  s.item_views,
  s.viewed_item,
  s.added_to_cart,
  s.began_checkout,
  s.added_payment,
  IF(p.transactions IS NULL, 0, 1) AS purchased,
  IFNULL(p.transactions, 0) AS transactions,
  IFNULL(p.revenue, 0) AS revenue
FROM sessions s
LEFT JOIN purchase_by_session p
  ON s.user_pseudo_id = p.user_pseudo_id AND s.session_id = p.session_id;
