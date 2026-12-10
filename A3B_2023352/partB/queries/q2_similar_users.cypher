MATCH (t:User {id: $target_user})-[a:RATED]->(m:Movie)<-[b:RATED]-(o:User)
WHERE a.rating >= $like_threshold
  AND b.rating >= $like_threshold
  AND o.id <> $target_user
RETURN o.id AS other_user_id, count(DISTINCT m) AS common_likes
ORDER BY common_likes DESC, other_user_id ASC
LIMIT $topk
