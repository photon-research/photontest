export type JournalEntryType = "note" | "hypothesis" | "observation" | "conclusion";

export interface JournalEntry {
  id: string;
  session_id: string;
  run_id: string | null;
  title: string;
  content: string;
  entry_type: JournalEntryType;
  created_at: string;
  updated_at: string;
}

export interface JournalEntryCreate {
  run_id?: string | null;
  title: string;
  content: string;
  entry_type?: JournalEntryType;
}

export interface JournalEntryUpdate {
  title?: string;
  content?: string;
  entry_type?: JournalEntryType;
}
