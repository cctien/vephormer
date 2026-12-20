"""Run records, publishing, queues and memo tiers, for any task a repository runs.

Nothing here imports the repository it serves: the checkout's paths, the tier's
buckets and credentials, and the tasks a queue runs are handed in.
"""
