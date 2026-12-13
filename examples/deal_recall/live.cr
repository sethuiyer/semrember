require "http/server"
require "./recall"

# Only the bundled fixtures are served. Free-text trials never enter the list.
scorer = DealRecall::Scorer.new
report = scorer.score(File.read("#{__DIR__}/deals.csv"), synthetic: true)
page = DealRecall.standalone(report.merge({live: true}))
address = "127.0.0.1:7474"

server = HTTP::Server.new do |context|
  request = context.request
  response = context.response
  response.headers["Cache-Control"] = "no-store"
  response.headers["X-Frame-Options"] = "DENY"
  response.headers["X-Content-Type-Options"] = "nosniff"
  if request.headers["Host"]? != address
    response.status_code = 403
  elsif request.method == "GET" && request.path == "/"
    response.content_type = "text/html; charset=utf-8"
    response.print page
  elsif request.method == "POST" && request.path == "/score"
    if request.headers["Origin"]? != "http://#{address}"
      response.status_code = 403
    elsif !(1..8192).includes?(request.content_length || 0) || request.headers.has_key?("Transfer-Encoding")
      response.status_code = 413
    elsif body = request.body
      note = body.gets_to_end
      if note.valid_encoding? && !note.blank?
        response.content_type = "application/json"
        scorer.classify(note.strip).to_json(response)
      else
        response.status_code = 400
      end
    else
      response.status_code = 400
    end
  else
    response.status_code = 404
  end
end
server.bind_tcp("127.0.0.1", 7474)
puts "Open http://#{address} and choose Try a note. Press Ctrl+C to stop."
server.listen
