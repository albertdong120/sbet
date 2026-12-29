"use client";
import { useEffect, useState } from "react";
import Link from "next/link";
import { api } from "@/lib/api";

type Sport = { id: string; name: string; status: string; note: string };

export default function Home() {
  const [sports, setSports] = useState<Sport[]>([]);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.sports().then(setSports).catch((e) => setErr(String(e)));
  }, []);

  // Planned sports keep coming back from /api/sports; they just don't render.
  const live = sports.filter((s) => s.status === "live");

  return (
    <main>
      <h1 className="wordmark">sbet</h1>

      {err && (
        <div className="err">
          No API at <span className="mono">{api.base}</span>.
        </div>
      )}

      {live.map((s) => (
        <div key={s.id} className="sport-box">
          <Link href={`/${s.id}`} className="sport-btn">
            {s.id.toUpperCase()}
          </Link>
          <div className="sport-links">
            <Link href={`/features`}>features</Link>
            <Link href={`/audit`}>audit</Link>
          </div>
        </div>
      ))}
    </main>
  );
}
