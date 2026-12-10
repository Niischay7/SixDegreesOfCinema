MATCH (t:User {id: $target_user})-[a:RATED]->(ma:Movie)<-[b:RATED]-(x:User)-[c:RATED]->(mb:Movie)
WHERE a.rating >= $like_threshold
  AND b.rating >= $like_threshold
  AND c.rating >= $like_threshold
  AND x <> t
  AND NOT EXISTS { MATCH (t)-[:RATED]->(mb) }
RETURN mb.id AS movie_id, mb.title AS title, count(DISTINCT x) AS support
ORDER BY support DESC, movie_id ASC
LIMIT $topk
